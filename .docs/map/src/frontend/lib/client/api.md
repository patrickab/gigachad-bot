# `src/frontend/lib/client/api`

The web frontend's typed calls to the backend's HTTP routes, grouped into files by topic.

Keeps the route paths, request shapes and error quirks of ordinary requests in one place, so most of the browser code asks for a result instead of building requests; the addresses of sockets, event streams and most files are built outside it, mainly in the sibling `urls.ts`. The shared live state of the client is built on these calls; its event streams open connections of their own.

A request goes through the shared HTTP client and its answer is returned; where the backend's generated schema is loose, the answer is usually only cast to a hand-kept domain type, not checked, and a factory action's answer takes whatever type its caller names. A request answered with an error status throws an `ApiError`, except in the check whether the backend is reachable, and several families give 409 a meaning of its own, such as a question no longer open or uncommitted changes. `index.ts` gathers the modules into one import, except `references.ts`, which builds on that import to attach a file by its path or save a text one, and except the requests that delete, rename and move documents, which the sibling `state` directory wraps with the announcements and list re-reads they need. Nothing is kept between calls apart from recently uploaded media and the `blob:` URLs of files, which `uploads.ts` holds in memory.

## Boundaries

- Generic request helpers belong in the sibling `http` directory: every export of a module `index.ts` re-exports whole becomes public; of `documents.ts` it lists the public names one by one (`index.ts`)
- No module listed in `index.ts` may import `references.ts`, and `index.ts` must not list it: it imports from the index, so either would make a cycle (`index.ts`)
- Application code imports it from within `src/frontend/lib/client`: its top level, `state` and `streams`; tests elsewhere in the frontend mock or load it directly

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
| [`decisions.ts`](api/decisions.ts.md)             | Backend calls to list the decisions the factory's supervisors took for the user and to overrule one. |
| [`documents.ts`](api/documents.ts.md)             | Backend calls that list, create, move, rename and delete the documents of projects and loose notes. |
| [`factory.ts`](api/factory.ts.md)                 | Backend calls to the agent factory: run any factory action, control task previews and read task diffs. |
| [`fileroots.ts`](api/fileroots.ts.md)             | Backend calls for folders mounted from the backend's disk: listing, mounting, cloning, reading and writing files. |
| [`findings.ts`](api/findings.ts.md)               | Backend calls to read, dismiss, reopen and clean up what agents found wrong or worth doing in a repository. |
| [`git.ts`](api/git.ts.md)                         | Backend calls for git worktrees and uncommitted changes of mounted folders. |
| [`index.ts`](api/index.ts.md)                     | Collects the backend call modules, one per route family, into one import. |
| [`jupyter.ts`](api/jupyter.ts.md)                 | Backend calls that list, start and shut down the Jupyter kernel of a notebook. |
| [`latex.ts`](api/latex.ts.md)                     | Backend calls that build LaTeX documents, jump between source and PDF, and offer slide templates. |
| [`library.ts`](api/library.ts.md)                 | Calls to the store: find, read, install and remove agents, skills and connectors. |
| [`logins.ts`](api/logins.ts.md)                   | Backend calls to sign in to and out of any service that needs a login, such as a model provider. |
| [`memory.ts`](api/memory.ts.md)                   | Backend calls that read and edit the memory agents keep about the user. |
| [`models.ts`](api/models.ts.md)                   | Backend calls for the model catalogue, model settings and the system prompts. |
| [`perf.ts`](api/perf.ts.md)                       | Sends what the page measured about its own performance to the backend for storage. |
| [`pi.ts`](api/pi.ts.md)                           | Backend calls that support the agent composer: repositories, agents, file completion, pasted videos and Pi packages. |
| [`plugins.ts`](api/plugins.ts.md)                 | Backend calls that list a project's plugins, load a plugin's page and run its actions. |
| [`projects.ts`](api/projects.ts.md)               | Backend calls for projects, their kanban cards and the chats saved inside them. |
| [`references.ts`](api/references.ts.md)           | Attaches any app or disk file to a chat as a live reference and saves text edits back to its source. |
| [`repoMap.ts`](api/repoMap.ts.md)                 | Reads what the repo map knows of a repository, by its name there, through the backend from the machine's explorer.… |
| [`schedules.ts`](api/schedules.ts.md)             | Backend calls to manage the user's scheduled tasks, which run an agent at set times. |
| [`shareLinks.ts`](api/shareLinks.ts.md)           | Backend calls to create, check, revoke and open share links for documents and canvases. |
| [`system.ts`](api/system.ts.md)                   | Backend calls for app config, user settings, provider usage, text recognition, dictation and redeploy. |
| [`threadWorkspace.ts`](api/threadWorkspace.ts.md) | Backend calls for a thread's code workspace and preview, its subagents, and the lists of threads with such work. |
| [`threads.ts`](api/threads.ts.md)                 | Backend calls for agent threads: start, send, interrupt, remove turns, read transcripts and answer requests. |
| [`uploads.ts`](api/uploads.ts.md)                 | Uploads, parses and deletes chat attachments, and keeps recent media in memory to avoid downloading it again. |
| [`vaultAccess.ts`](api/vaultAccess.ts.md)         | What agents may use of the owner's password managers, for logins with host access. Only references travel, never a… |
| [`workbench.ts`](api/workbench.ts.md)             | Backend calls that prepare a file for the workbench editor and open the agent chat attached to it. |
| [`zettelkasten.ts`](api/zettelkasten.ts.md)       | Backend calls to search, read, edit, move and delete the user's linked notes (zettelkasten) and their folders. |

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
| [`callFactory`](api/factory.ts.md#interface-callFactory) | function | ×21 | ×29 | Run a factory action and answer its result unchecked as `T`. | `src/frontend/lib/client/api/factory.ts:16-26` |
| [`loadFileViewerText`](api/fileroots.ts.md#interface-loadFileViewerText) | function | ×9 | ×17 |  | `src/frontend/lib/client/api/fileroots.ts:81-84` |
| [`PiRepository`](api/pi.ts.md#interface-PiRepository) | type | ×6 | ×22 |  | `src/frontend/lib/client/api/pi.ts:8` |
| [`writeRootFile`](api/fileroots.ts.md#interface-writeRootFile) | function | ×6 | ×6 | Write a mounted file. | `src/frontend/lib/client/api/fileroots.ts:76-79` |
| [`ChatListing`](api/chat.ts.md#interface-ChatListing) | type | ×5 | ×16 | A chat of the user, project chats included. | `src/frontend/lib/client/api/chat.ts:93` |
| [`ZettelkastenEntry`](api/zettelkasten.ts.md#interface-ZettelkastenEntry) | type | ×5 | ×11 | A note as the list shows it; `name` identifies it and is what `[[name]]` links to. | `src/frontend/lib/client/api/zettelkasten.ts:6` |
| [`attachReference`](api/references.ts.md#interface-attachReference) | function | ×5 | ×5 | Attach any document as a live reference, which is read again on every send. `path` is an absolute path or a stored… | `src/frontend/lib/client/api/references.ts:20-26` |
| [`canvasEndpoint`](api/canvases.ts.md#interface-canvasEndpoint) | function | ×5 | ×5 |  | `src/frontend/lib/client/api/canvases.ts:15-17` |
| [`loadChatHistory`](api/chat.ts.md#interface-loadChatHistory) | function | ×5 | ×7 |  | `src/frontend/lib/client/api/chat.ts:47-51` |
| [`CanvasEndpoint`](api/canvases.ts.md#interface-CanvasEndpoint) | type | ×4 | ×9 | The encoded API path of one canvas, as its owner or a share link reaches it. | `src/frontend/lib/client/api/canvases.ts:13` |
| [`fetchThreadBranches`](api/threads.ts.md#interface-fetchThreadBranches) | function | ×4 | ×5 | The branches a new thread in `cwd` can start from; null when it gets no workspace of its own. | `src/frontend/lib/client/api/threads.ts:51-53` |
| [`mediaSource`](api/uploads.ts.md#interface-mediaSource) | function | ×4 | ×7 | The source to show an attachment from: the uploaded file while this page has it, else `url`. | `src/frontend/lib/client/api/uploads.ts:56-59` |
| [`sendToThread`](api/threads.ts.md#interface-sendToThread) | function | ×4 | ×6 | Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice. | `src/frontend/lib/client/api/threads.ts:150-153` |
| [`uploadFile`](api/uploads.ts.md#interface-uploadFile) | function | ×4 | ×5 |  | `src/frontend/lib/client/api/uploads.ts:72-78` |
| [`ApiCredit`](api/system.ts.md#interface-ApiCredit) | type | ×3 | ×6 |  | `src/frontend/lib/client/api/system.ts:37` |
| [`FindingRef`](api/findings.ts.md#interface-FindingRef) | type | ×3 | ×21 |  | `src/frontend/lib/client/api/findings.ts:8` |
| [`FindingsPanel`](api/findings.ts.md#interface-FindingsPanel) | type | ×3 | ×11 |  | `src/frontend/lib/client/api/findings.ts:6` |
| [`Login`](api/logins.ts.md#interface-Login) | type | ×3 | ×7 |  | `src/frontend/lib/client/api/logins.ts:6` |
| [`UserSettingsData`](api/system.ts.md#interface-UserSettingsData) | type | ×3 | ×24 |  | `src/frontend/lib/client/api/system.ts:83` |
| [`createDocument`](api/documents.ts.md#interface-createDocument) | function | ×3 | ×3 | Store the new document `name`, rejected with 409 when the name is taken. | `src/frontend/lib/client/api/documents.ts:59-61` |
| [`deleteThread`](api/threads.ts.md#interface-deleteThread) | function | ×3 | ×4 |  | `src/frontend/lib/client/api/threads.ts:188-190` |
| [`interruptThread`](api/threads.ts.md#interface-interruptThread) | function | ×3 | ×3 | Stop the running turn; the answer alone still holds the messages that waited. A host with an older backend answers… | `src/frontend/lib/client/api/threads.ts:164-166` |
| [`runThreadCommand`](api/threads.ts.md#interface-runThreadCommand) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/threads.ts:202-204` |
| [`saveChat`](api/projects.ts.md#interface-saveChat) | function | ×3 | ×3 | Save a chat to `historyFile`, as a tab of project `projectSlug` when it belongs to that one. Resolves to the chat's new… | `src/frontend/lib/client/api/projects.ts:64-72` |
| [`writeBinaryDocument`](api/documents.ts.md#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/client/api/documents.ts:74-77` |
| [`FindingHead`](api/findings.ts.md#interface-FindingHead) | type | ×2 | ×16 |  | `src/frontend/lib/client/api/findings.ts:9` |
| [`HostChoice`](api/system.ts.md#interface-HostChoice) | type | ×2 | ×3 |  | `src/frontend/lib/client/api/system.ts:115` |
| [`LoginMethod`](api/logins.ts.md#interface-LoginMethod) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/logins.ts:7` |
| [`MachineStatus`](api/system.ts.md#interface-MachineStatus) | type | ×2 | ×4 |  | `src/frontend/lib/client/api/system.ts:114` |
| [`NewThread`](api/threads.ts.md#interface-NewThread) | type | ×2 | ×4 | A new coding thread. | `src/frontend/lib/client/api/threads.ts:16` |
| [`OpenedWorkbenchChat`](api/workbench.ts.md#interface-OpenedWorkbenchChat) | interface | ×2 | ×9 | An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute… | `src/frontend/lib/client/api/workbench.ts:59-66` |
| [`PageRecord`](api/perf.ts.md#interface-PageRecord) | interface | ×2 | ×4 | One measurement: numbers are finite and not negative, `bytes` and `count` whole, `count` at least 1; what is unknown is… | `src/frontend/lib/client/api/perf.ts:8-18` |
| [`PiFileScope`](api/pi.ts.md#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder. | `src/frontend/lib/client/api/pi.ts:11` |
| [`SignInFlow`](api/logins.ts.md#interface-SignInFlow) | type | ×2 | ×6 |  | `src/frontend/lib/client/api/logins.ts:8` |
| [`StoreItem`](api/library.ts.md#interface-StoreItem) | type | ×2 | ×7 |  | `src/frontend/lib/client/api/library.ts:6` |
| [`StoreItemDetail`](api/library.ts.md#interface-StoreItemDetail) | type | ×2 | ×2 |  | `src/frontend/lib/client/api/library.ts:7` |
| [`addFileRoot`](api/fileroots.ts.md#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/fileroots.ts:46-48` |
| [`applyArchitectureOperations`](api/architecture.ts.md#interface-applyArchitectureOperations) | function | ×2 | ×3 | Apply `ops` to the current model; rejects with ApiError 400 and a reason when one no longer fits it. `file` is where… | `src/frontend/lib/client/api/architecture.ts:22-24` |
| [`archiveThread`](api/threads.ts.md#interface-archiveThread) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:184-186` |
| [`callFactory`](api/factory.ts.md#interface-callFactory) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/api/index.ts:31` |
| [`cascadeDelete`](api/chat.ts.md#interface-cascadeDelete) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/chat.ts:87-90` |
| [`deleteAttachment`](api/uploads.ts.md#interface-deleteAttachment) | function | ×2 | ×4 |  | `src/frontend/lib/client/api/uploads.ts:93-96` |
| [`fetchHosts`](api/system.ts.md#interface-fetchHosts) | function | ×2 | ×2 | The hosts of the network, each asked now whether its gigachad answers. | `src/frontend/lib/client/api/system.ts:121-123` |
| [`fetchLegacySessionItems`](api/threads.ts.md#interface-fetchLegacySessionItems) | function | ×2 | ×3 | The whole transcript of a Pi or OMP session file that is not a thread. `held`, the items of an earlier read, saves… | `src/frontend/lib/client/api/threads.ts:131-140` |
| [`fetchModels`](api/models.ts.md#interface-fetchModels) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/models.ts:5-7` |
| [`fetchPiCatalog`](api/models.ts.md#interface-fetchPiCatalog) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/models.ts:24-26` |
| [`fetchPiRepositories`](api/pi.ts.md#interface-fetchPiRepositories) | function | ×2 | ×2 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/client/api/pi.ts:14-16` |
| [`fetchPrompts`](api/models.ts.md#interface-fetchPrompts) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/models.ts:32-35` |
| [`fetchRootDiffFiles`](api/git.ts.md#interface-fetchRootDiffFiles) | function | ×2 | ×2 | Files of the git working tree at a mounted root that differ from HEAD. | `src/frontend/lib/client/api/git.ts:33-35` |
| [`fetchThread`](api/threads.ts.md#interface-fetchThread) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/threads.ts:73-75` |
| [`fetchThreadCommands`](api/threads.ts.md#interface-fetchThreadCommands) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/threads.ts:192-195` |
| [`fetchThreadDefaults`](api/threads.ts.md#interface-fetchThreadDefaults) | function | ×2 | ×2 | The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a… | `src/frontend/lib/client/api/threads.ts:41-43` |
| [`fetchThreadHistory`](api/threads.ts.md#interface-fetchThreadHistory) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadHistory`](api/threads.ts.md#interface-fetchThreadHistory) | function | ×2 | ×2 | An imported thread's history before the import, read from its original file. | `src/frontend/lib/client/api/threads.ts:143-147` |
| [`fetchThreadItems`](api/threads.ts.md#interface-fetchThreadItems) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadItems`](api/threads.ts.md#interface-fetchThreadItems) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/threads.ts:91-96` |
| [`fileRootTree`](api/fileroots.ts.md#interface-fileRootTree) | function | ×2 | ×2 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/client/api/fileroots.ts:42-44` |
| [`findSynctexSource`](api/latex.ts.md#interface-findSynctexSource) | function | ×2 | ×2 | The source spot of a double-click in the PDF built from *root*. Rejects with ApiError 404 when there is none, 503… | `src/frontend/lib/client/api/latex.ts:20-23` |
| [`hostKey`](api/system.ts.md#interface-hostKey) | constant | ×2 | ×5 | Tells hosts of one name apart. | `src/frontend/lib/client/api/system.ts:118` |
| [`listAllChats`](api/chat.ts.md#interface-listAllChats) | function | ×2 | ×2 | Every chat of the user, newest first. | `src/frontend/lib/client/api/chat.ts:102-105` |
| [`listRootFiles`](api/fileroots.ts.md#interface-listRootFiles) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/fileroots.ts:10-12` |
| [`loadTexProject`](api/latex.ts.md#interface-loadTexProject) | function | ×2 | ×2 | The LaTeX project the file at absolute *path* belongs to. | `src/frontend/lib/client/api/latex.ts:11-13` |
| [`markWorkbenchChatInformed`](api/workbench.ts.md#interface-markWorkbenchChatInformed) | function | ×2 | ×2 | Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. | `src/frontend/lib/client/api/workbench.ts:96-99` |
| [`markZettelkastenNoteRead`](api/zettelkasten.ts.md#interface-markZettelkastenNoteRead) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/zettelkasten.ts:19-21` |
| [`parseFiles`](api/uploads.ts.md#interface-parseFiles) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/uploads.ts:87-91` |
| [`postSideQuestion`](api/threads.ts.md#interface-postSideQuestion) | function | ×2 | ×2 | A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. | `src/frontend/lib/client/api/threads.ts:255-257` |
| [`prepareWorkbench`](api/workbench.ts.md#interface-prepareWorkbench) | function | ×2 | ×2 | Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. | `src/frontend/lib/client/api/workbench.ts:13-15` |
| [`readArchitecture`](api/architecture.ts.md#interface-readArchitecture) | function | ×2 | ×2 | The whole model: every view, with saved positions applied; empty for a project without an architecture. | `src/frontend/lib/client/api/architecture.ts:14-16` |
| [`readThreadWorkspaceDiff`](api/threadWorkspace.ts.md#interface-readThreadWorkspaceDiff) | function | ×2 | ×2 | The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started. | `src/frontend/lib/client/api/threadWorkspace.ts:81-83` |
| [`reportWidgetError`](api/threads.ts.md#interface-reportWidgetError) | function | ×2 | ×2 | Hand a script error of a shown widget to the thread's agent with the next message. | `src/frontend/lib/client/api/threads.ts:316-319` |
| [`retryThreadWorkspace`](api/threadWorkspace.ts.md#interface-retryThreadWorkspace) | function | ×2 | ×2 | Merge the workspace again after a failed merge, checks included. | `src/frontend/lib/client/api/threadWorkspace.ts:55-57` |
| [`runThreadShell`](api/threads.ts.md#interface-runThreadShell) | function | ×2 | ×2 | Run a shell command in the thread's folder; with `context` its output goes to the agent with the next message. | `src/frontend/lib/client/api/threads.ts:159-161` |
| [`searchChats`](api/chat.ts.md#interface-searchChats) | function | ×2 | ×2 | Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats. | `src/frontend/lib/client/api/chat.ts:108-111` |
| [`uploadFactoryImage`](api/factory.ts.md#interface-uploadFactoryImage) | function | ×2 | ×2 | Store an image for a task's request or message on the host, resolves to its absolute path. | `src/frontend/lib/client/api/factory.ts:54-57` |
| [`writeArchitectureSource`](api/architecture.ts.md#interface-writeArchitectureSource) | function | ×2 | ×2 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/client/api/architecture.ts:32-35` |
| [`writeReference`](api/references.ts.md#interface-writeReference) | function | ×2 | ×2 | Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it. | `src/frontend/lib/client/api/references.ts:36-42` |
| [`zettelkastenNote`](api/zettelkasten.ts.md#interface-zettelkastenNote) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/zettelkasten.ts:15-17` |
| [`ApiCredit`](api/system.ts.md#interface-ApiCredit) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`ApiError`](http/request.ts.md#interface-ApiError) | re-export | ×1 | ×3 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/api/index.ts:2` |
| [`ChatSearchHit`](api/chat.ts.md#interface-ChatSearchHit) | type | ×1 | ×1 | A chat holding the query, with its first matches. | `src/frontend/lib/client/api/chat.ts:99` |
| [`ChatSearchMatch`](api/chat.ts.md#interface-ChatSearchMatch) | type | ×1 | ×1 | One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text. | `src/frontend/lib/client/api/chat.ts:96` |
| [`ClaudeAccounts`](api/system.ts.md#interface-ClaudeAccounts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`ClaudeAccounts`](api/system.ts.md#interface-ClaudeAccounts) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:12` |
| [`Explanation`](api/findings.ts.md#interface-Explanation) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:11` |
| [`FindingDetails`](api/findings.ts.md#interface-FindingDetails) | type | ×1 | ×3 |  | `src/frontend/lib/client/api/findings.ts:10` |
| [`LegacySessionItems`](api/threads.ts.md#interface-LegacySessionItems) | interface | ×1 | ×2 |  | `src/frontend/lib/client/api/threads.ts:104-108` |
| [`Machine`](api/system.ts.md#interface-Machine) | type | ×1 | ×12 |  | `src/frontend/lib/client/api/system.ts:113` |
| [`NewThread`](api/threads.ts.md#interface-NewThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`PanelSection`](api/findings.ts.md#interface-PanelSection) | type | ×1 | ×1 | A collapsed section, filled only when asked for. | `src/frontend/lib/client/api/findings.ts:15` |
| [`PluginEntry`](api/plugins.ts.md#interface-PluginEntry) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:5` |
| [`PreparedWorkbench`](api/workbench.ts.md#interface-PreparedWorkbench) | interface | ×1 | ×2 |  | `src/frontend/lib/client/api/workbench.ts:7-10` |
| [`RemoveTurnOptions`](api/threads.ts.md#interface-RemoveTurnOptions) | interface | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:211-214` |
| [`ShareAccess`](api/shareLinks.ts.md#interface-ShareAccess) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:9` |
| [`ShareTarget`](api/shareLinks.ts.md#interface-ShareTarget) | type | ×1 | ×2 | One shareable resource of the owner: a document key or an asset path. | `src/frontend/lib/client/api/shareLinks.ts:12` |
| [`SharedResource`](api/shareLinks.ts.md#interface-SharedResource) | type | ×1 | ×1 | What a link opens and how. Only the resource's name is shown, never the owner's key. | `src/frontend/lib/client/api/shareLinks.ts:15` |
| [`ShownFolders`](api/fileroots.ts.md#interface-ShownFolders) | interface | ×1 | ×3 | What a read of the mount tree lists besides the mounts and their own entries. | `src/frontend/lib/client/api/fileroots.ts:32-39` |
| [`ShownFolders`](api/fileroots.ts.md#interface-ShownFolders) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`SignInQuestion`](api/logins.ts.md#interface-SignInQuestion) | type | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:9` |
| [`StoreItemIdentity`](api/library.ts.md#interface-StoreItemIdentity) | type | ×1 | ×2 | What tells an item from every other, installed or not. | `src/frontend/lib/client/api/library.ts:11` |
| [`StoreItemKind`](api/library.ts.md#interface-StoreItemKind) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/library.ts:9` |
| [`ThreadItemsRange`](api/threads.ts.md#interface-ThreadItemsRange) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`ThreadItemsRange`](api/threads.ts.md#interface-ThreadItemsRange) | interface | ×1 | ×1 | Which part of a transcript to read: the newest page, or the one before item `before`; it reaches back to item `since`,… | `src/frontend/lib/client/api/threads.ts:85-89` |
| [`ThreadWorkspaceChanges`](api/threadWorkspace.ts.md#interface-ThreadWorkspaceChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`ThreadWorkspaceChanges`](api/threadWorkspace.ts.md#interface-ThreadWorkspaceChanges) | type | ×1 | ×1 | The states that differ from the held ones, why a thread could not be read, and the threads to read one by one. | `src/frontend/lib/client/api/threadWorkspace.ts:9` |
| [`UsageReset`](api/system.ts.md#interface-UsageReset) | type | ×1 | ×4 |  | `src/frontend/lib/client/api/system.ts:19` |
| [`VaultAccessEntry`](api/vaultAccess.ts.md#interface-VaultAccessEntry) | type | ×1 | ×2 |  | `src/frontend/lib/client/api/vaultAccess.ts:5` |
| [`ZettelkastenNote`](api/zettelkasten.ts.md#interface-ZettelkastenNote) | type | ×1 | ×1 | A note with its Markdown text. | `src/frontend/lib/client/api/zettelkasten.ts:8` |
| [`addDocument`](api/documents.ts.md#interface-addDocument) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:30-32` |
| [`addProjectCard`](api/projects.ts.md#interface-addProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:39-42` |
| [`addRootFilesToProject`](api/documents.ts.md#interface-addRootFilesToProject) | function | ×1 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/client/api/documents.ts:14-16` |
| [`announceThread`](api/threads.ts.md#interface-announceThread) | function | ×1 | ×1 | Have the backend prepare the thread the user is about to start; it answers before the preparation is done. | `src/frontend/lib/client/api/threads.ts:65-67` |
| [`answerSignIn`](api/logins.ts.md#interface-answerSignIn) | function | ×1 | ×1 | Answer an open question; rejects with ApiError 409 when it is no longer open. | `src/frontend/lib/client/api/logins.ts:27-29` |
| [`answerThreadDialog`](api/threads.ts.md#interface-answerThreadDialog) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:206-209` |
| [`answerThreadSecret`](api/threads.ts.md#interface-answerThreadSecret) | function | ×1 | ×1 | Answer with a `bw://` or `op://` reference, which the backend resolves, or the literal value; rejects with ApiError 422… | `src/frontend/lib/client/api/threads.ts:287-292` |
| [`approveThreadPasskey`](api/threads.ts.md#interface-approveThreadPasskey) | function | ×1 | ×1 | Approve a passkey request; rejects with ApiError 422 and the reason when the vault cannot be used now. | `src/frontend/lib/client/api/threads.ts:295-298` |
| [`archiveThread`](api/threads.ts.md#interface-archiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`browseDirectories`](api/fileroots.ts.md#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/client/api/fileroots.ts:60-62` |
| [`buildLatex`](api/latex.ts.md#interface-buildLatex) | function | ×1 | ×1 | Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError… | `src/frontend/lib/client/api/latex.ts:6-8` |
| [`callPluginAction`](api/plugins.ts.md#interface-callPluginAction) | function | ×1 | ×1 | The JSON result of `action`; a failure rejects with an `ApiError` that carries the plugin's message. | `src/frontend/lib/client/api/plugins.ts:18-21` |
| [`cancelSignIn`](api/logins.ts.md#interface-cancelSignIn) | function | ×1 | ×1 | Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`. | `src/frontend/lib/client/api/logins.ts:32-34` |
| [`chooseTexRoot`](api/latex.ts.md#interface-chooseTexRoot) | function | ×1 | ×1 | Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project. | `src/frontend/lib/client/api/latex.ts:36-38` |
| [`cloneFileRoot`](api/fileroots.ts.md#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/client/api/fileroots.ts:51-53` |
| [`createArchitectureSource`](api/architecture.ts.md#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/client/api/architecture.ts:38-41` |
| [`createBranch`](api/chat.ts.md#interface-createBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:79-81` |
| [`createChatStream`](api/chat.ts.md#interface-createChatStream) | function | ×1 | ×1 | Stream the model's answer. Tool options are sent only when a tool is offered. | `src/frontend/lib/client/api/chat.ts:12-22` |
| [`createOCRStream`](api/system.ts.md#interface-createOCRStream) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:95-100` |
| [`createProject`](api/projects.ts.md#interface-createProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:23-25` |
| [`createPrompt`](api/models.ts.md#interface-createPrompt) | function | ×1 | ×1 | Store the new prompt `slug`, rejected with 409 when the slug is taken. | `src/frontend/lib/client/api/models.ts:50-52` |
| [`createScheduledTask`](api/schedules.ts.md#interface-createScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:11-13` |
| [`createShare`](api/shareLinks.ts.md#interface-createShare) | function | ×1 | ×1 | Issue the target's link secret, replacing any previous link. The backend never shows it again. | `src/frontend/lib/client/api/shareLinks.ts:27-29` |
| [`createTexProjectFile`](api/latex.ts.md#interface-createTexProjectFile) | function | ×1 | ×1 | Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path. | `src/frontend/lib/client/api/latex.ts:41-44` |
| [`createWorkbenchDocument`](api/workbench.ts.md#interface-createWorkbenchDocument) | function | ×1 | ×1 | Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path. | `src/frontend/lib/client/api/workbench.ts:22-25` |
| [`createWorktree`](api/git.ts.md#interface-createWorktree) | function | ×1 | ×1 | Pull `base`, then branch worktree `name` off it, returns the new worktree's path. | `src/frontend/lib/client/api/git.ts:12-14` |
| [`createZettelkastenFolder`](api/zettelkasten.ts.md#interface-createZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:47-49` |
| [`declineThreadSecret`](api/threads.ts.md#interface-declineThreadSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:300-303` |
| [`deleteArchitectureSources`](api/architecture.ts.md#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/client/api/architecture.ts:44-47` |
| [`deleteProject`](api/projects.ts.md#interface-deleteProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:27-29` |
| [`deleteProjectCard`](api/projects.ts.md#interface-deleteProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:49-52` |
| [`deletePrompt`](api/models.ts.md#interface-deletePrompt) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:59-61` |
| [`deleteScheduledTask`](api/schedules.ts.md#interface-deleteScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:27-29` |
| [`deleteThread`](api/threads.ts.md#interface-deleteThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`deleteWorktreeBranch`](api/git.ts.md#interface-deleteWorktreeBranch) | function | ×1 | ×1 | Throws ApiError 409 when the branch is not fully merged and `force` is off. | `src/frontend/lib/client/api/git.ts:27-30` |
| [`deleteZettelkastenFolder`](api/zettelkasten.ts.md#interface-deleteZettelkastenFolder) | function | ×1 | ×1 | Delete an empty folder; one that holds anything is refused. | `src/frontend/lib/client/api/zettelkasten.ts:56-58` |
| [`deleteZettelkastenNote`](api/zettelkasten.ts.md#interface-deleteZettelkastenNote) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:23-25` |
| [`dismissFindings`](api/findings.ts.md#interface-dismissFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:34-36` |
| [`editTopics`](api/memory.ts.md#interface-editTopics) | function | ×1 | ×1 | Apply `edits` as the user; edits on one topic are all-or-nothing, each reports its result in order. | `src/frontend/lib/client/api/memory.ts:16-19` |
| [`editZettelkastenNote`](api/zettelkasten.ts.md#interface-editZettelkastenNote) | function | ×1 | ×1 | Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with. | `src/frontend/lib/client/api/zettelkasten.ts:28-30` |
| [`enableScheduledTask`](api/schedules.ts.md#interface-enableScheduledTask) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/schedules.ts:19-21` |
| [`fetchAgents`](api/pi.ts.md#interface-fetchAgents) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchAgents`](api/pi.ts.md#interface-fetchAgents) | function | ×1 | ×1 | The agents a new thread can start with, the user's own first. | `src/frontend/lib/client/api/pi.ts:19-21` |
| [`fetchBackendConfig`](api/system.ts.md#interface-fetchBackendConfig) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchBackendConfig`](api/system.ts.md#interface-fetchBackendConfig) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:65-67` |
| [`fetchBranchMeta`](api/chat.ts.md#interface-fetchBranchMeta) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:43-45` |
| [`fetchBranchMeta`](api/chat.ts.md#interface-fetchBranchMeta) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`fetchChatSkills`](api/chat.ts.md#interface-fetchChatSkills) | function | ×1 | ×1 | The skills a plain chat calls by opening a message with `$&lt;name>`. | `src/frontend/lib/client/api/chat.ts:25-27` |
| [`fetchChatTools`](api/chat.ts.md#interface-fetchChatTools) | function | ×1 | ×1 | The names of the tools a chat may enable. | `src/frontend/lib/client/api/chat.ts:114-116` |
| [`fetchChatTools`](api/chat.ts.md#interface-fetchChatTools) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`fetchClaudeAccounts`](api/system.ts.md#interface-fetchClaudeAccounts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchClaudeAccounts`](api/system.ts.md#interface-fetchClaudeAccounts) | function | ×1 | ×1 | The Claude subscriptions Pi can use: the one it uses now and the others. Host-access logins only. | `src/frontend/lib/client/api/system.ts:15-17` |
| [`fetchClaudeApiKeys`](api/system.ts.md#interface-fetchClaudeApiKeys) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchClaudeApiKeys`](api/system.ts.md#interface-fetchClaudeApiKeys) | function | ×1 | ×1 | The Claude accounts with an API key and an estimate of what is left of their credits, never the keys. | `src/frontend/lib/client/api/system.ts:40-42` |
| [`fetchHarnesses`](api/threads.ts.md#interface-fetchHarnesses) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchHarnesses`](api/threads.ts.md#interface-fetchHarnesses) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:36-38` |
| [`fetchHosts`](api/system.ts.md#interface-fetchHosts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchKernelSpecs`](api/jupyter.ts.md#interface-fetchKernelSpecs) | function | ×1 | ×1 | The kernel environments for the notebook at absolute `path`, and the one it opens with. | `src/frontend/lib/client/api/jupyter.ts:6-8` |
| [`fetchLogins`](api/logins.ts.md#interface-fetchLogins) | function | ×1 | ×1 | What can be signed in to, of one `kind` such as `provider`. | `src/frontend/lib/client/api/logins.ts:12-14` |
| [`fetchMachineStatuses`](api/system.ts.md#interface-fetchMachineStatuses) | function | ×1 | ×1 | Asks every machine now; takes seconds when one does not answer. | `src/frontend/lib/client/api/system.ts:136-138` |
| [`fetchMachines`](api/system.ts.md#interface-fetchMachines) | function | ×1 | ×1 | The machines whose compute agents may use. | `src/frontend/lib/client/api/system.ts:126-128` |
| [`fetchModels`](api/models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchPiCatalog`](api/models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchPiFiles`](api/pi.ts.md#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked. | `src/frontend/lib/client/api/pi.ts:24-27` |
| [`fetchPiPackages`](api/pi.ts.md#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/pi.ts:41-43` |
| [`fetchPlotFigure`](api/chat.ts.md#interface-fetchPlotFigure) | function | ×1 | ×1 | The figure of a plot stored as the sandbox file `assetPath`, which never changes. | `src/frontend/lib/client/api/chat.ts:30-32` |
| [`fetchPreviewModels`](api/system.ts.md#interface-fetchPreviewModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchPreviewModels`](api/system.ts.md#interface-fetchPreviewModels) | function | ×1 | ×1 | What this preview's model calls run on, as gateway ids; null outside a preview. | `src/frontend/lib/client/api/system.ts:56-58` |
| [`fetchPromptBlocks`](api/models.ts.md#interface-fetchPromptBlocks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:41-43` |
| [`fetchPromptList`](api/models.ts.md#interface-fetchPromptList) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:37-39` |
| [`fetchPromptRaw`](api/models.ts.md#interface-fetchPromptRaw) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:45-47` |
| [`fetchPrompts`](api/models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchProviderUsage`](api/system.ts.md#interface-fetchProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchProviderUsage`](api/system.ts.md#interface-fetchProviderUsage) | function | ×1 | ×1 | Subscription usage per Pi login; `refresh` asks the providers instead of answering a value up to a minute old. | `src/frontend/lib/client/api/system.ts:8-10` |
| [`fetchReasoningLevels`](api/models.ts.md#interface-fetchReasoningLevels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchReasoningLevels`](api/models.ts.md#interface-fetchReasoningLevels) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:9-11` |
| [`fetchRootDiffContent`](api/git.ts.md#interface-fetchRootDiffContent) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/git.ts:42-44` |
| [`fetchRootFileDiff`](api/git.ts.md#interface-fetchRootFileDiff) | function | ×1 | ×1 | Unified patch of one changed file, `supported` is false for binary or oversized files. | `src/frontend/lib/client/api/git.ts:38-40` |
| [`fetchScheduledTasks`](api/schedules.ts.md#interface-fetchScheduledTasks) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:7-9` |
| [`fetchSideQuestions`](api/threads.ts.md#interface-fetchSideQuestions) | function | ×1 | ×1 | The thread's side-question forks, oldest first. | `src/frontend/lib/client/api/threads.ts:260-262` |
| [`fetchSignIn`](api/logins.ts.md#interface-fetchSignIn) | function | ×1 | ×2 | The state of a running sign-in; no event announces a change, so ask again. | `src/frontend/lib/client/api/logins.ts:22-24` |
| [`fetchSkills`](api/threads.ts.md#interface-fetchSkills) | function | ×1 | ×1 | The user's skill library; it belongs to no thread. | `src/frontend/lib/client/api/threads.ts:198-200` |
| [`fetchStoreItem`](api/library.ts.md#interface-fetchStoreItem) | function | ×1 | ×1 | An item that is not installed is downloaded first, which can take over a minute; ApiError 503 when it takes too long. | `src/frontend/lib/client/api/library.ts:21-23` |
| [`fetchStoreItems`](api/library.ts.md#interface-fetchStoreItems) | function | ×1 | ×1 | `source`: a catalogue's id, `installed` or `own`; absent: everything but the catalogues that only their own search… | `src/frontend/lib/client/api/library.ts:14-18` |
| [`fetchTaskRuns`](api/schedules.ts.md#interface-fetchTaskRuns) | function | ×1 | ×1 | The task's last runs, newest first. | `src/frontend/lib/client/api/schedules.ts:32-34` |
| [`fetchThread`](api/threads.ts.md#interface-fetchThread) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadConfiguration`](api/threads.ts.md#interface-fetchThreadConfiguration) | function | ×1 | ×1 | What the thread runs on now; rejects with ApiError 404 or 400 once its agent was deleted or became invalid. | `src/frontend/lib/client/api/threads.ts:46-48` |
| [`fetchThreadContextBreakdown`](api/threads.ts.md#interface-fetchThreadContextBreakdown) | function | ×1 | ×1 | Where the thread's context tokens go; rejects with ApiError 409 when the harness cannot tell. | `src/frontend/lib/client/api/threads.ts:244-246` |
| [`fetchThreadContextUsage`](api/threads.ts.md#interface-fetchThreadContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadContextUsage`](api/threads.ts.md#interface-fetchThreadContextUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:274-276` |
| [`fetchThreadPending`](api/threads.ts.md#interface-fetchThreadPending) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadPending`](api/threads.ts.md#interface-fetchThreadPending) | function | ×1 | ×1 | The messages waiting for delivery, oldest first; rejects with ApiError 409 when the harness has neither steer nor queue. | `src/frontend/lib/client/api/threads.ts:227-229` |
| [`fetchThreadPlot`](api/threads.ts.md#interface-fetchThreadPlot) | function | ×1 | ×1 | The figure of a plot the thread's agent showed, by the id of its part. | `src/frontend/lib/client/api/threads.ts:322-325` |
| [`fetchThreadSecrets`](api/threads.ts.md#interface-fetchThreadSecrets) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadSecrets`](api/threads.ts.md#interface-fetchThreadSecrets) | function | ×1 | ×1 | The thread's open secret requests, oldest first. | `src/frontend/lib/client/api/threads.ts:279-282` |
| [`fetchThreadToolStatus`](api/threads.ts.md#interface-fetchThreadToolStatus) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadToolStatus`](api/threads.ts.md#interface-fetchThreadToolStatus) | function | ×1 | ×1 | The tool-server status lines set now on the thread. | `src/frontend/lib/client/api/threads.ts:249-252` |
| [`fetchThreadUiParts`](api/threads.ts.md#interface-fetchThreadUiParts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadUiParts`](api/threads.ts.md#interface-fetchThreadUiParts) | function | ×1 | ×1 | The thread's UI-only tool output, oldest first. | `src/frontend/lib/client/api/threads.ts:306-309` |
| [`fetchThreadUsage`](api/threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadUsage`](api/threads.ts.md#interface-fetchThreadUsage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:311-313` |
| [`fetchThreads`](api/threads.ts.md#interface-fetchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreads`](api/threads.ts.md#interface-fetchThreads) | function | ×1 | ×1 | Every listed thread, or only `threadIds`; one the list does not show is left out of the answer. | `src/frontend/lib/client/api/threads.ts:56-58` |
| [`fetchToolOutput`](api/threads.ts.md#interface-fetchToolOutput) | function | ×1 | ×1 | The whole text of a tool output that the items carry shortened. | `src/frontend/lib/client/api/threads.ts:99-102` |
| [`fetchUsageReport`](api/threads.ts.md#interface-fetchUsageReport) | function | ×1 | ×1 | The usage dashboard's report; `refresh` counts sessions that changed since the last refresh too. | `src/frontend/lib/client/api/threads.ts:265-272` |
| [`fetchUserSettings`](api/system.ts.md#interface-fetchUserSettings) | function | ×1 | ×1 | The signed-in user's settings; unset ones are absent. | `src/frontend/lib/client/api/system.ts:86-88` |
| [`fetchVaultAccess`](api/vaultAccess.ts.md#interface-fetchVaultAccess) | function | ×1 | ×2 |  | `src/frontend/lib/client/api/vaultAccess.ts:7-9` |
| [`fetchWorkbenchChats`](api/workbench.ts.md#interface-fetchWorkbenchChats) | function | ×1 | ×1 | The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. | `src/frontend/lib/client/api/workbench.ts:90-93` |
| [`fetchWorktrees`](api/git.ts.md#interface-fetchWorktrees) | function | ×1 | ×1 | The clone's worktrees, with counts for those the sidebar shows; `checkout` names the selected one. | `src/frontend/lib/client/api/git.ts:7-9` |
| [`fetchWorktrees`](api/git.ts.md#interface-fetchWorktrees) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/api/index.ts:12` |
| [`fileRootPaths`](api/fileroots.ts.md#interface-fileRootPaths) | function | ×1 | ×1 | The absolute paths of the mounts that exist, without listing their files. | `src/frontend/lib/client/api/fileroots.ts:26-29` |
| [`fileRootTree`](api/fileroots.ts.md#interface-fileRootTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`fileRootsEnabled`](api/fileroots.ts.md#interface-fileRootsEnabled) | function | ×1 | ×1 | Whether any file root is mounted, without listing its files. | `src/frontend/lib/client/api/fileroots.ts:21-23` |
| [`fileRootsEnabled`](api/fileroots.ts.md#interface-fileRootsEnabled) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`fileViewerRawETag`](api/fileroots.ts.md#interface-fileViewerRawETag) | function | ×1 | ×1 | The ETag of the file's raw bytes, asked for with only the first of them; null when the answer names none. | `src/frontend/lib/client/api/fileroots.ts:87-91` |
| [`findSlideEnd`](api/latex.ts.md#interface-findSlideEnd) | function | ×1 | ×1 | The source line where a new slide after the one on 1-based *page* goes. Rejects with ApiError 404 when there is none,… | `src/frontend/lib/client/api/latex.ts:31-33` |
| [`findSynctexView`](api/latex.ts.md#interface-findSynctexView) | function | ×1 | ×1 | The spot of 1-based *line* of *file* in the PDF built from *root*. Rejects with ApiError 404 when there is none, 403… | `src/frontend/lib/client/api/latex.ts:26-28` |
| [`getFactoryPreview`](api/factory.ts.md#interface-getFactoryPreview) | function | ×1 | ×1 | The task's preview, null when none was started. | `src/frontend/lib/client/api/factory.ts:41-43` |
| [`getFactoryTaskDiff`](api/factory.ts.md#interface-getFactoryTaskDiff) | function | ×1 | ×1 | The task's code changes against its target branch or the commit it started on. | `src/frontend/lib/client/api/factory.ts:31-33` |
| [`installConnectorAt`](api/library.ts.md#interface-installConnectorAt) | function | ×1 | ×1 | Install the MCP server that answers at `url`. | `src/frontend/lib/client/api/library.ts:31-33` |
| [`installStoreItem`](api/library.ts.md#interface-installStoreItem) | function | ×1 | ×1 | Install the item, or update it to its present version; as slow as `fetchStoreItem`. | `src/frontend/lib/client/api/library.ts:26-28` |
| [`isBackendReachable`](api/system.ts.md#interface-isBackendReachable) | function | ×1 | ×1 | Whether the backend and its database answer requests right now; never rejects. | `src/frontend/lib/client/api/system.ts:72-81` |
| [`keepLocalFile`](api/uploads.ts.md#interface-keepLocalFile) | function | ×1 | ×1 | Show and read the attachment at `url` from `file` from now on. | `src/frontend/lib/client/api/uploads.ts:39-48` |
| [`keepThreadPreview`](api/threadWorkspace.ts.md#interface-keepThreadPreview) | function | ×1 | ×1 | Count the running preview as used, so the backend does not stop it as idle; starts nothing. | `src/frontend/lib/client/api/threadWorkspace.ts:71-73` |
| [`landThreadWorkspace`](api/threadWorkspace.ts.md#interface-landThreadWorkspace) | function | ×1 | ×1 | Land the thread's workspace on its target branch. | `src/frontend/lib/client/api/threadWorkspace.ts:50-52` |
| [`listAllDocuments`](api/documents.ts.md#interface-listAllDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:22-24` |
| [`listAllDocuments`](api/documents.ts.md#interface-listAllDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |
| [`listChatHistories`](api/chat.ts.md#interface-listChatHistories) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:39-41` |
| [`listChatHistories`](api/chat.ts.md#interface-listChatHistories) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`listDecided`](api/decisions.ts.md#interface-listDecided) | function | ×1 | ×1 | The factory's decisions of the session `origin`, newest first. | `src/frontend/lib/client/api/decisions.ts:6-9` |
| [`listDecided`](api/decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/api/index.ts:32` |
| [`listNotes`](api/documents.ts.md#interface-listNotes) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:26-28` |
| [`listNotes`](api/documents.ts.md#interface-listNotes) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |
| [`listPlugins`](api/plugins.ts.md#interface-listPlugins) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/api/index.ts:22` |
| [`listPlugins`](api/plugins.ts.md#interface-listPlugins) | function | ×1 | ×1 | The plugins of every project that has one, by project slug. | `src/frontend/lib/client/api/plugins.ts:9-11` |
| [`listProjectDocuments`](api/documents.ts.md#interface-listProjectDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/documents.ts:18-20` |
| [`listProjectDocuments`](api/documents.ts.md#interface-listProjectDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |
| [`listProjects`](api/projects.ts.md#interface-listProjects) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/api/index.ts:21` |
| [`listProjects`](api/projects.ts.md#interface-listProjects) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:11-14` |
| [`loadCanvasSnapshot`](api/canvases.ts.md#interface-loadCanvasSnapshot) | function | ×1 | ×1 | The canvas and its `revision`, from which the change stream can go on without a gap. | `src/frontend/lib/client/api/canvases.ts:41-46` |
| [`loadLatexTemplates`](api/latex.ts.md#interface-loadLatexTemplates) | function | ×1 | ×1 | The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation. | `src/frontend/lib/client/api/latex.ts:53-55` |
| [`loadPluginPage`](api/plugins.ts.md#interface-loadPluginPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/plugins.ts:13-15` |
| [`loadProject`](api/projects.ts.md#interface-loadProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:19-21` |
| [`loadTemplateSets`](api/latex.ts.md#interface-loadTemplateSets) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/api/index.ts:30` |
| [`loadTemplateSets`](api/latex.ts.md#interface-loadTemplateSets) | function | ×1 | ×1 | The template sets a new presentation can start from. | `src/frontend/lib/client/api/latex.ts:58-60` |
| [`localFile`](api/uploads.ts.md#interface-localFile) | function | ×1 | ×1 | The file this page uploaded as the attachment at `url`, undefined once it is no longer kept. | `src/frontend/lib/client/api/uploads.ts:51-53` |
| [`markThreadReadNow`](api/threads.ts.md#interface-markThreadReadNow) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`markThreadReadNow`](api/threads.ts.md#interface-markThreadReadNow) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:176-178` |
| [`mergeBranch`](api/chat.ts.md#interface-mergeBranch) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:83-85` |
| [`moveHistoryItem`](api/chat.ts.md#interface-moveHistoryItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/chat.ts:75-77` |
| [`moveProjectCard`](api/projects.ts.md#interface-moveProjectCard) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:44-47` |
| [`moveZettelkastenNote`](api/zettelkasten.ts.md#interface-moveZettelkastenNote) | function | ×1 | ×1 | Move a note into `folder`, "" for unsorted. | `src/frontend/lib/client/api/zettelkasten.ts:38-40` |
| [`objectUrlOf`](api/uploads.ts.md#interface-objectUrlOf) | function | ×1 | ×1 | The `blob:` URL of `file`, the same one until `releaseObjectUrl`. | `src/frontend/lib/client/api/uploads.ts:22-28` |
| [`openDefaultWorktree`](api/git.ts.md#interface-openDefaultWorktree) | function | ×1 | ×1 | Open the inferred default branch without pulling or switching the main checkout. | `src/frontend/lib/client/api/git.ts:17-19` |
| [`openPdfAnnotations`](api/canvases.ts.md#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/client/api/canvases.ts:7-10` |
| [`openWorkbenchChat`](api/workbench.ts.md#interface-openWorkbenchChat) | function | ×1 | ×4 | Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the… | `src/frontend/lib/client/api/workbench.ts:80-87` |
| [`overruleDecided`](api/decisions.ts.md#interface-overruleDecided) | function | ×1 | ×1 | Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled. | `src/frontend/lib/client/api/decisions.ts:12-14` |
| [`pastePiVideo`](api/pi.ts.md#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to the path that follows `@`. Absolute, as the session may… | `src/frontend/lib/client/api/pi.ts:33-36` |
| [`pickPreviewModel`](api/system.ts.md#interface-pickPreviewModel) | function | ×1 | ×1 | Let this preview run `model`, a stored selector. Only for a pick in a model menu. | `src/frontend/lib/client/api/system.ts:61-63` |
| [`pinThread`](api/threads.ts.md#interface-pinThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`pinThread`](api/threads.ts.md#interface-pinThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:172-174` |
| [`postTaskQuestion`](api/factory.ts.md#interface-postTaskQuestion) | function | ×1 | ×1 | A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it. | `src/frontend/lib/client/api/factory.ts:36-38` |
| [`postThread`](api/threads.ts.md#interface-postThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`postThread`](api/threads.ts.md#interface-postThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:60-62` |
| [`promoteToTexProject`](api/latex.ts.md#interface-promoteToTexProject) | function | ×1 | ×1 | Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder. | `src/frontend/lib/client/api/latex.ts:47-50` |
| [`putThreadModel`](api/threads.ts.md#interface-putThreadModel) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:168-170` |
| [`readArchitecture`](api/architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/api/index.ts:20` |
| [`readFileRootRendered`](api/fileroots.ts.md#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:64-67` |
| [`readFindingDetails`](api/findings.ts.md#interface-readFindingDetails) | function | ×1 | ×1 | The details of `findings` in the order asked. | `src/frontend/lib/client/api/findings.ts:28-32` |
| [`readFindingsPanel`](api/findings.ts.md#interface-readFindingsPanel) | function | ×1 | ×1 | With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill. | `src/frontend/lib/client/api/findings.ts:18-25` |
| [`readRepoMapGraph`](api/repoMap.ts.md#interface-readRepoMapGraph) | constant | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:22-23` |
| [`readRepoMapPage`](api/repoMap.ts.md#interface-readRepoMapPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:25-27` |
| [`readRepoMapSearchIndex`](api/repoMap.ts.md#interface-readRepoMapSearchIndex) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:29-31` |
| [`readShareAccess`](api/shareLinks.ts.md#interface-readShareAccess) | function | ×1 | ×1 | What the target's live link allows, null without one. | `src/frontend/lib/client/api/shareLinks.ts:21-24` |
| [`readSharedResource`](api/shareLinks.ts.md#interface-readSharedResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:35-37` |
| [`readSubagentReport`](api/threadWorkspace.ts.md#interface-readSubagentReport) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readSubagentReport`](api/threadWorkspace.ts.md#interface-readSubagentReport) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threadWorkspace.ts:40-43` |
| [`readSubagentThreads`](api/threadWorkspace.ts.md#interface-readSubagentThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readSubagentThreads`](api/threadWorkspace.ts.md#interface-readSubagentThreads) | function | ×1 | ×1 | The ids of the user's threads whose background subagents still work, also while the thread itself is idle. | `src/frontend/lib/client/api/threadWorkspace.ts:31-33` |
| [`readThreadSubagents`](api/threadWorkspace.ts.md#interface-readThreadSubagents) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readThreadSubagents`](api/threadWorkspace.ts.md#interface-readThreadSubagents) | function | ×1 | ×1 | The subagents the thread started, oldest first, ended ones included. | `src/frontend/lib/client/api/threadWorkspace.ts:36-38` |
| [`readThreadWorkspace`](api/threadWorkspace.ts.md#interface-readThreadWorkspace) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readThreadWorkspace`](api/threadWorkspace.ts.md#interface-readThreadWorkspace) | function | ×1 | ×3 | The thread's workspace and its preview's status; never starts a preview. | `src/frontend/lib/client/api/threadWorkspace.ts:14-16` |
| [`readThreadWorkspaceChanges`](api/threadWorkspace.ts.md#interface-readThreadWorkspaceChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readThreadWorkspaceChanges`](api/threadWorkspace.ts.md#interface-readThreadWorkspaceChanges) | function | ×1 | ×1 | Read the workspaces of many threads; `versions` names by thread the version of the state the caller holds, null for an… | `src/frontend/lib/client/api/threadWorkspace.ts:19-23` |
| [`readTopic`](api/memory.ts.md#interface-readTopic) | function | ×1 | ×1 | A topic with its facts. | `src/frontend/lib/client/api/memory.ts:11-13` |
| [`readUnmergedThreads`](api/threadWorkspace.ts.md#interface-readUnmergedThreads) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readUnmergedThreads`](api/threadWorkspace.ts.md#interface-readUnmergedThreads) | function | ×1 | ×2 | The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included; `threadId`… | `src/frontend/lib/client/api/threadWorkspace.ts:26-28` |
| [`releaseObjectUrl`](api/uploads.ts.md#interface-releaseObjectUrl) | function | ×1 | ×1 | Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`). | `src/frontend/lib/client/api/uploads.ts:31-36` |
| [`removeClaudeAccount`](api/system.ts.md#interface-removeClaudeAccount) | function | ×1 | ×1 | Forget a subscription Pi does not use now. | `src/frontend/lib/client/api/system.ts:33-35` |
| [`removeClaudeApiKey`](api/system.ts.md#interface-removeClaudeApiKey) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/system.ts:49-51` |
| [`removeFileRoot`](api/fileroots.ts.md#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:55-57` |
| [`removeStoreItem`](api/library.ts.md#interface-removeStoreItem) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/library.ts:35-37` |
| [`removeThreadTurn`](api/threads.ts.md#interface-removeThreadTurn) | function | ×1 | ×1 | Remove `turn` and every later turn; answers them, oldest first. Rejects with ApiError 409 while a turn runs. No event… | `src/frontend/lib/client/api/threads.ts:220-224` |
| [`removeVaultAccess`](api/vaultAccess.ts.md#interface-removeVaultAccess) | function | ×1 | ×2 | Take the entry from agents on every host; the password manager keeps its item. | `src/frontend/lib/client/api/vaultAccess.ts:20-22` |
| [`removeWorktree`](api/git.ts.md#interface-removeWorktree) | function | ×1 | ×2 | Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. | `src/frontend/lib/client/api/git.ts:22-24` |
| [`renameProject`](api/projects.ts.md#interface-renameProject) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:35-37` |
| [`renameThread`](api/threads.ts.md#interface-renameThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`renameThread`](api/threads.ts.md#interface-renameThread) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:180-182` |
| [`renameThreadWorkspace`](api/threadWorkspace.ts.md#interface-renameThreadWorkspace) | function | ×1 | ×1 | Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or… | `src/frontend/lib/client/api/threadWorkspace.ts:60-62` |
| [`renameZettelkastenFolder`](api/zettelkasten.ts.md#interface-renameZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:51-53` |
| [`reopenFindings`](api/findings.ts.md#interface-reopenFindings) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:38-40` |
| [`replaceScheduledTask`](api/schedules.ts.md#interface-replaceScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:15-17` |
| [`resetProviderUsage`](api/system.ts.md#interface-resetProviderUsage) | function | ×1 | ×1 | Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once. | `src/frontend/lib/client/api/system.ts:22-25` |
| [`reviewThreadWorkspace`](api/threadWorkspace.ts.md#interface-reviewThreadWorkspace) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threadWorkspace.ts:45-47` |
| [`revokeShare`](api/shareLinks.ts.md#interface-revokeShare) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:31-33` |
| [`runScheduledTask`](api/schedules.ts.md#interface-runScheduledTask) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/schedules.ts:23-25` |
| [`saveAllowedSecret`](api/vaultAccess.ts.md#interface-saveAllowedSecret) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/vaultAccess.ts:11-13` |
| [`saveClaudeApiKey`](api/system.ts.md#interface-saveClaudeApiKey) | function | ×1 | ×1 | Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month. | `src/frontend/lib/client/api/system.ts:45-47` |
| [`saveMachines`](api/system.ts.md#interface-saveMachines) | function | ×1 | ×1 | Replace the whole list. | `src/frontend/lib/client/api/system.ts:131-133` |
| [`saveModelDefaults`](api/models.ts.md#interface-saveModelDefaults) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:28-30` |
| [`saveModelProviders`](api/models.ts.md#interface-saveModelProviders) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:13-18` |
| [`saveModelTabOrder`](api/models.ts.md#interface-saveModelTabOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:20-22` |
| [`savePasskeyAccess`](api/vaultAccess.ts.md#interface-savePasskeyAccess) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/vaultAccess.ts:15-17` |
| [`savePrompt`](api/models.ts.md#interface-savePrompt) | function | ×1 | ×1 | Save the prompt `slug`, over the stored one when it exists. | `src/frontend/lib/client/api/models.ts:55-57` |
| [`savePromptOrder`](api/models.ts.md#interface-savePromptOrder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/models.ts:63-65` |
| [`searchRootFiles`](api/fileroots.ts.md#interface-searchRootFiles) | function | ×1 | ×2 | The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the… | `src/frontend/lib/client/api/fileroots.ts:15-18` |
| [`searchThreads`](api/threads.ts.md#interface-searchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`searchThreads`](api/threads.ts.md#interface-searchThreads) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threads.ts:69-71` |
| [`selectThreadPreview`](api/threadWorkspace.ts.md#interface-selectThreadPreview) | function | ×1 | ×2 | Start the preview of the thread's workspace because the user opens it; `hasFreshData` restarts it on a new copy of the… | `src/frontend/lib/client/api/threadWorkspace.ts:65-68` |
| [`sendPageRecords`](api/perf.ts.md#interface-sendPageRecords) | function | ×1 | ×1 | Store 1 to 200 `records`, all refused when one is invalid. `isAgent`: an agent's browser measured them. `keepalive`… | `src/frontend/lib/client/api/perf.ts:21-23` |
| [`setProjectArchived`](api/projects.ts.md#interface-setProjectArchived) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/projects.ts:31-33` |
| [`shareLinkUrl`](api/shareLinks.ts.md#interface-shareLinkUrl) | function | ×1 | ×1 | The page opening a link. The secret rides in the fragment, which browsers never send to the page's host. | `src/frontend/lib/client/api/shareLinks.ts:48-50` |
| [`sharedCanvasEndpoint`](api/shareLinks.ts.md#interface-sharedCanvasEndpoint) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:43-45` |
| [`sharedContentUrl`](api/shareLinks.ts.md#interface-sharedContentUrl) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/shareLinks.ts:39-41` |
| [`shutdownKernel`](api/jupyter.ts.md#interface-shutdownKernel) | function | ×1 | ×1 | Shut the kernel of the notebook at `path` down, whether or not one runs. | `src/frontend/lib/client/api/jupyter.ts:16-18` |
| [`signOut`](api/logins.ts.md#interface-signOut) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/logins.ts:36-38` |
| [`startFactoryPreview`](api/factory.ts.md#interface-startFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:45-47` |
| [`startFindingsCleanUp`](api/findings.ts.md#interface-startFindingsCleanUp) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/findings.ts:42-44` |
| [`startKernel`](api/jupyter.ts.md#interface-startKernel) | function | ×1 | ×2 | Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one. | `src/frontend/lib/client/api/jupyter.ts:11-13` |
| [`startRedeploy`](api/system.ts.md#interface-startRedeploy) | function | ×1 | ×1 | Start the production redeploy, the backend restarts shortly after. Host-access logins only. | `src/frontend/lib/client/api/system.ts:109-111` |
| [`startSignIn`](api/logins.ts.md#interface-startSignIn) | function | ×1 | ×1 | Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions. | `src/frontend/lib/client/api/logins.ts:17-19` |
| [`steerThreadMessage`](api/threads.ts.md#interface-steerThreadMessage) | function | ×1 | ×1 | Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`. | `src/frontend/lib/client/api/threads.ts:238-241` |
| [`stopFactoryPreview`](api/factory.ts.md#interface-stopFactoryPreview) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/factory.ts:49-51` |
| [`stopThreadPreview`](api/threadWorkspace.ts.md#interface-stopThreadPreview) | function | ×1 | ×1 | Stop the preview until the user or the agent opens it again. | `src/frontend/lib/client/api/threadWorkspace.ts:76-78` |
| [`storeWorkbenchDiagram`](api/workbench.ts.md#interface-storeWorkbenchDiagram) | function | ×1 | ×1 | Store a diagram's drawing as PDF next to the LaTeX file at *path*, its file named after *name*. | `src/frontend/lib/client/api/workbench.ts:38-40` |
| [`storeWorkbenchImage`](api/workbench.ts.md#interface-storeWorkbenchImage) | function | ×1 | ×1 | Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder… | `src/frontend/lib/client/api/workbench.ts:28-30` |
| [`storeWorkbenchPlot`](api/workbench.ts.md#interface-storeWorkbenchPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown. | `src/frontend/lib/client/api/workbench.ts:33-35` |
| [`storeZettelkastenPlot`](api/zettelkasten.ts.md#interface-storeZettelkastenPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them. | `src/frontend/lib/client/api/zettelkasten.ts:33-35` |
| [`submitCanvasMutations`](api/canvases.ts.md#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/client/api/canvases.ts:49-51` |
| [`switchClaudeAccount`](api/system.ts.md#interface-switchClaudeAccount) | function | ×1 | ×1 | Have Pi use another subscription, on every host and in running threads too. | `src/frontend/lib/client/api/system.ts:28-30` |
| [`takeBackThreadMessage`](api/threads.ts.md#interface-takeBackThreadMessage) | function | ×1 | ×1 | Take a waiting message off the queue and answer its content; rejects with ApiError 409 once the agent is taking it, 404… | `src/frontend/lib/client/api/threads.ts:232-235` |
| [`threadImageUrl`](api/threads.ts.md#interface-threadImageUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`threadImageUrl`](api/threads.ts.md#interface-threadImageUrl) | function | ×1 | ×1 | URL of an image a transcript item refers to, usable as an `&lt;img>` src. | `src/frontend/lib/client/api/threads.ts:26-29` |
| [`threadThumbnailUrl`](api/threads.ts.md#interface-threadThumbnailUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`threadThumbnailUrl`](api/threads.ts.md#interface-threadThumbnailUrl) | function | ×1 | ×1 | URL of a small preview of the engine's image at `imageUrl` (`threadImageUrl`), sharp up to 200 CSS px at a phone's… | `src/frontend/lib/client/api/threads.ts:32-34` |
| [`topicTree`](api/memory.ts.md#interface-topicTree) | function | ×1 | ×1 | The topics below `path` with all levels under them, the whole tree without it. | `src/frontend/lib/client/api/memory.ts:6-8` |
| [`transcribeDictation`](api/system.ts.md#interface-transcribeDictation) | function | ×1 | ×2 | Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence. | `src/frontend/lib/client/api/system.ts:103-106` |
| [`updateUserSettings`](api/system.ts.md#interface-updateUserSettings) | function | ×1 | ×2 | Change the named settings, `null` resets one to its default, and answer the stored ones. The request outlives the page. | `src/frontend/lib/client/api/system.ts:91-93` |
| [`zettelkastenFolders`](api/zettelkasten.ts.md#interface-zettelkastenFolders) | function | ×1 | ×1 | The names of all folders, the empty ones too. | `src/frontend/lib/client/api/zettelkasten.ts:43-45` |
| [`zettelkastenNotes`](api/zettelkasten.ts.md#interface-zettelkastenNotes) | function | ×1 | ×2 | The notes that hold every word of `query`, the last changed first; all of them for an empty one. | `src/frontend/lib/client/api/zettelkasten.ts:11-13` |

**`callFactory`** · `src/frontend/lib/client/api/factory.ts:16-26` · function · ×21 files · ×29 uses

```ts
export function callFactory<T>(
  action: FactoryActionName,
  params: Record<string, unknown> = {},
  options: { origin?: string } = {},
): Promise<T>
```

Run a factory action and answer its result unchecked as `T`.
- A refusal rejects with an `ApiError` that carries the factory's message, `code` (`invalid`, `not_found`, `busy`, `refused`,
  `failed`) and `detail` (`{force: true}` on a removal `force` would allow)
- `options.origin` names the Pi session the call is made for

**`loadFileViewerText`** · `src/frontend/lib/client/api/fileroots.ts:81-84` · function · ×9 files · ×17 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

**`PiRepository`** · `src/frontend/lib/client/api/pi.ts:8` · type · ×6 files · ×22 uses

```ts
export type PiRepository
```

**`writeRootFile`** · `src/frontend/lib/client/api/fileroots.ts:76-79` · function · ×6 files · ×6 uses

```ts
export async function writeRootFile(path: string, content: string, base: string | undefined): Promise<string | undefined>
```

Write a mounted file.
- With `base`, the text `content` was made from, changes the file got since are merged in and the stored text is answered;
  rejects with ApiError 409, without writing, when they touch the same lines or the file is a `.canvas` or `.ipynb`
- With a `base` that is not empty a file that is gone is not written anew: rejects with ApiError 409 and code `file_gone`
- Without `base` the file is overwritten whatever it holds

**`ChatListing`** · `src/frontend/lib/client/api/chat.ts:93` · type · ×5 files · ×16 uses

```ts
export type ChatListing
```

A chat of the user, project chats included.

**`ZettelkastenEntry`** · `src/frontend/lib/client/api/zettelkasten.ts:6` · type · ×5 files · ×11 uses

```ts
export type ZettelkastenEntry
```

A note as the list shows it; `name` identifies it and is what `[[name]]` links to.

**`attachReference`** · `src/frontend/lib/client/api/references.ts:20-26` · function · ×5 files · ×5 uses

```ts
export async function attachReference(path: string): Promise<Attachment>
```

Attach any document as a live reference, which is read again on every send. `path` is an absolute path or a stored document's key.

**`canvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:15-17` · function · ×5 files · ×5 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

**`loadChatHistory`** · `src/frontend/lib/client/api/chat.ts:47-51` · function · ×5 files · ×7 uses

```ts
export async function loadChatHistory(filename: string): Promise<ChatHistory>
```

**`CanvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:13` · type · ×4 files · ×9 uses

```ts
export type CanvasEndpoint
```

The encoded API path of one canvas, as its owner or a share link reaches it.

**`fetchThreadBranches`** · `src/frontend/lib/client/api/threads.ts:51-53` · function · ×4 files · ×5 uses

```ts
export function fetchThreadBranches(cwd: string): Promise<ThreadBranches | null>
```

The branches a new thread in `cwd` can start from; null when it gets no workspace of its own.

**`mediaSource`** · `src/frontend/lib/client/api/uploads.ts:56-59` · function · ×4 files · ×7 uses

```ts
export function mediaSource(url: string): string
```

The source to show an attachment from: the uploaded file while this page has it, else `url`.

**`sendToThread`** · `src/frontend/lib/client/api/threads.ts:150-153` · function · ×4 files · ×6 uses

```ts
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode, messageKey?: string): Promise<void>
```

Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice.

**`uploadFile`** · `src/frontend/lib/client/api/uploads.ts:72-78` · function · ×4 files · ×5 uses

```ts
export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment>
```

**`ApiCredit`** · `src/frontend/lib/client/api/system.ts:37` · type · ×3 files · ×6 uses

```ts
export type ApiCredit
```

**`FindingRef`** · `src/frontend/lib/client/api/findings.ts:8` · type · ×3 files · ×21 uses

```ts
export type FindingRef
```

**`FindingsPanel`** · `src/frontend/lib/client/api/findings.ts:6` · type · ×3 files · ×11 uses

```ts
export type FindingsPanel
```

**`Login`** · `src/frontend/lib/client/api/logins.ts:6` · type · ×3 files · ×7 uses

```ts
export type Login
```

**`UserSettingsData`** · `src/frontend/lib/client/api/system.ts:83` · type · ×3 files · ×24 uses

```ts
export type UserSettingsData
```

**`createDocument`** · `src/frontend/lib/client/api/documents.ts:59-61` · function · ×3 files · ×3 uses

```ts
export async function createDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

Store the new document `name`, rejected with 409 when the name is taken.

**`deleteThread`** · `src/frontend/lib/client/api/threads.ts:188-190` · function · ×3 files · ×4 uses

```ts
export function deleteThread(threadId: ThreadId): Promise<void>
```

**`interruptThread`** · `src/frontend/lib/client/api/threads.ts:164-166` · function · ×3 files · ×3 uses

```ts
export function interruptThread(threadId: ThreadId): Promise<Interruption | undefined>
```

Stop the running turn; the answer alone still holds the messages that waited. A host with an older backend answers nothing.

**`runThreadCommand`** · `src/frontend/lib/client/api/threads.ts:202-204` · function · ×3 files · ×3 uses

```ts
export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void>
```

**`saveChat`** · `src/frontend/lib/client/api/projects.ts:64-72` · function · ×3 files · ×3 uses

```ts
export async function saveChat(
  historyFile: string, projectSlug: string | null, messages: Message[],
  options: SaveChatOptions & { chatId: string; title: string },
): Promise<string>
```

Save a chat to `historyFile`, as a tab of project `projectSlug` when it belongs to that one.
Resolves to the chat's new revision. With an `expectedRevision` the file no longer has, rejects with an `ApiError` of status 412.

**`writeBinaryDocument`** · `src/frontend/lib/client/api/documents.ts:74-77` · function · ×3 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

**`FindingHead`** · `src/frontend/lib/client/api/findings.ts:9` · type · ×2 files · ×16 uses

```ts
export type FindingHead
```

**`HostChoice`** · `src/frontend/lib/client/api/system.ts:115` · type · ×2 files · ×3 uses

```ts
export type HostChoice
```

**`LoginMethod`** · `src/frontend/lib/client/api/logins.ts:7` · type · ×2 files · ×4 uses

```ts
export type LoginMethod
```

**`MachineStatus`** · `src/frontend/lib/client/api/system.ts:114` · type · ×2 files · ×4 uses

```ts
export type MachineStatus
```

**`NewThread`** · `src/frontend/lib/client/api/threads.ts:16` · type · ×2 files · ×4 uses

```ts
export type NewThread
```

A new coding thread.

**`OpenedWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:59-66` · interface · ×2 files · ×9 uses

```ts
export interface OpenedWorkbenchChat
```

An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets.

**`PageRecord`** · `src/frontend/lib/client/api/perf.ts:8-18` · interface · ×2 files · ×4 uses

```ts
export interface PageRecord
```

One measurement: numbers are finite and not negative, `bytes` and `count` whole, `count` at least 1; what is unknown is left out.

**`PiFileScope`** · `src/frontend/lib/client/api/pi.ts:11` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder.

**`SignInFlow`** · `src/frontend/lib/client/api/logins.ts:8` · type · ×2 files · ×6 uses

```ts
export type SignInFlow
```

**`StoreItem`** · `src/frontend/lib/client/api/library.ts:6` · type · ×2 files · ×7 uses

```ts
export type StoreItem
```

**`StoreItemDetail`** · `src/frontend/lib/client/api/library.ts:7` · type · ×2 files · ×2 uses

```ts
export type StoreItemDetail
```

**`addFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:46-48` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<void>
```

**`applyArchitectureOperations`** · `src/frontend/lib/client/api/architecture.ts:22-24` · function · ×2 files · ×3 uses

```ts
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace>
```

Apply `ops` to the current model; rejects with ApiError 400 and a reason when one no longer fits it.
`file` is where new top-level elements are written, null for operations that name their own file.

**`archiveThread`** · `src/frontend/lib/client/api/threads.ts:184-186` · function · ×2 files · ×2 uses

```ts
export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void>
```

**`callFactory`** · `src/frontend/lib/client/api/index.ts:31` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](api/factory.ts.md#interface-callFactory)

**`cascadeDelete`** · `src/frontend/lib/client/api/chat.ts:87-90` · function · ×2 files · ×2 uses

```ts
export async function cascadeDelete(filename: string): Promise<Schemas["CascadeDeleted"]>
```

**`deleteAttachment`** · `src/frontend/lib/client/api/uploads.ts:93-96` · function · ×2 files · ×4 uses

```ts
export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void>
```

**`fetchHosts`** · `src/frontend/lib/client/api/system.ts:121-123` · function · ×2 files · ×2 uses

```ts
export async function fetchHosts(signal?: AbortSignal): Promise<HostChoice[]>
```

The hosts of the network, each asked now whether its gigachad answers.

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:131-140` · function · ×2 files · ×3 uses

```ts
export async function fetchLegacySessionItems(sessionId: string, held: ThreadItem[] = []): Promise<LegacySessionItems>
```

The whole transcript of a Pi or OMP session file that is not a thread.
`held`, the items of an earlier read, saves sending those that can no longer change.

**`fetchModels`** · `src/frontend/lib/client/api/models.ts:5-7` · function · ×2 files · ×2 uses

```ts
export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse>
```

**`fetchPiCatalog`** · `src/frontend/lib/client/api/models.ts:24-26` · function · ×2 files · ×3 uses

```ts
export async function fetchPiCatalog(refresh = false): Promise<PiCatalog>
```

**`fetchPiRepositories`** · `src/frontend/lib/client/api/pi.ts:14-16` · function · ×2 files · ×2 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

**`fetchPrompts`** · `src/frontend/lib/client/api/models.ts:32-35` · function · ×2 files · ×2 uses

```ts
export async function fetchPrompts(signal?: AbortSignal): Promise<Record<string, string>>
```

**`fetchRootDiffFiles`** · `src/frontend/lib/client/api/git.ts:33-35` · function · ×2 files · ×2 uses

```ts
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles>
```

Files of the git working tree at a mounted root that differ from HEAD.

**`fetchThread`** · `src/frontend/lib/client/api/threads.ts:73-75` · function · ×2 files · ×3 uses

```ts
export function fetchThread(threadId: ThreadId): Promise<ThreadSummary>
```

**`fetchThreadCommands`** · `src/frontend/lib/client/api/threads.ts:192-195` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadCommands(threadId: ThreadId): Promise<ThreadCommand[]>
```

**`fetchThreadDefaults`** · `src/frontend/lib/client/api/threads.ts:41-43` · function · ×2 files · ×2 uses

```ts
export function fetchThreadDefaults(cwd: string, agent?: string | null): Promise<ThreadDefaults>
```

The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a model.

**`fetchThreadHistory`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadHistory)

**`fetchThreadHistory`** · `src/frontend/lib/client/api/threads.ts:143-147` · function · ×2 files · ×2 uses

```ts
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems>
```

An imported thread's history before the import, read from its original file.

**`fetchThreadItems`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadItems)

**`fetchThreadItems`** · `src/frontend/lib/client/api/threads.ts:91-96` · function · ×2 files · ×3 uses

```ts
export async function fetchThreadItems(threadId: ThreadId, { signal, ...range }: ThreadItemsRange & { signal?: AbortSignal } = {}): Promise<ThreadItemsPage>
```

**`fileRootTree`** · `src/frontend/lib/client/api/fileroots.ts:42-44` · function · ×2 files · ×2 uses

```ts
export async function fileRootTree({ worktrees = [], expanded = [], whole = [] }: ShownFolders = {}, signal?: AbortSignal): Promise<RootTree>
```

Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead.

**`findSynctexSource`** · `src/frontend/lib/client/api/latex.ts:20-23` · function · ×2 files · ×2 uses

```ts
export function findSynctexSource(root: string, page: number, x: number, y: number, word = "", offset = 0, occurrence = 0): Promise<SynctexClickedSource>
```

The source spot of a double-click in the PDF built from *root*. Rejects with ApiError 404 when there is none, 503 without `synctex`.
- *page* is 1-based, *x* and *y* are PDF points from its top-left corner
- *word* is the clicked word, *offset* the 0-based clicked character in it, *occurrence* its 0-based place among equal words of its line

**`hostKey`** · `src/frontend/lib/client/api/system.ts:118` · constant · ×2 files · ×5 uses

```ts
export const hostKey
```

Tells hosts of one name apart.

**`listAllChats`** · `src/frontend/lib/client/api/chat.ts:102-105` · function · ×2 files · ×2 uses

```ts
export async function listAllChats(signal?: AbortSignal): Promise<ChatListing[]>
```

Every chat of the user, newest first.

**`listRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:10-12` · function · ×2 files · ×2 uses

```ts
export async function listRootFiles(): Promise<{ enabled: boolean; files: RootFile[] }>
```

**`loadTexProject`** · `src/frontend/lib/client/api/latex.ts:11-13` · function · ×2 files · ×2 uses

```ts
export function loadTexProject(path: string): Promise<TexProject>
```

The LaTeX project the file at absolute *path* belongs to.

**`markWorkbenchChatInformed`** · `src/frontend/lib/client/api/workbench.ts:96-99` · function · ×2 files · ×2 uses

```ts
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink>
```

Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link.

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/api/zettelkasten.ts:19-21` · function · ×2 files · ×2 uses

```ts
export async function markZettelkastenNoteRead(name: string): Promise<void>
```

**`parseFiles`** · `src/frontend/lib/client/api/uploads.ts:87-91` · function · ×2 files · ×2 uses

```ts
export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]>
```

**`postSideQuestion`** · `src/frontend/lib/client/api/threads.ts:255-257` · function · ×2 files · ×2 uses

```ts
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary>
```

A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it.

**`prepareWorkbench`** · `src/frontend/lib/client/api/workbench.ts:13-15` · function · ×2 files · ×2 uses

```ts
export function prepareWorkbench(path: string): Promise<PreparedWorkbench>
```

Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back.

**`readArchitecture`** · `src/frontend/lib/client/api/architecture.ts:14-16` · function · ×2 files · ×2 uses

```ts
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace>
```

The whole model: every view, with saved positions applied; empty for a project without an architecture.

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/api/threadWorkspace.ts:81-83` · function · ×2 files · ×2 uses

```ts
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges>
```

The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started.

**`reportWidgetError`** · `src/frontend/lib/client/api/threads.ts:316-319` · function · ×2 files · ×2 uses

```ts
export async function reportWidgetError(threadId: string, widget: string, message: string): Promise<void>
```

Hand a script error of a shown widget to the thread's agent with the next message.

**`retryThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:55-57` · function · ×2 files · ×2 uses

```ts
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Merge the workspace again after a failed merge, checks included.

**`runThreadShell`** · `src/frontend/lib/client/api/threads.ts:159-161` · function · ×2 files · ×2 uses

```ts
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun>
```

Run a shell command in the thread's folder; with `context` its output goes to the agent with the next message.

**`searchChats`** · `src/frontend/lib/client/api/chat.ts:108-111` · function · ×2 files · ×2 uses

```ts
export async function searchChats(query: string, limit = 20, signal?: AbortSignal): Promise<ChatSearchHit[]>
```

Chats whose question or answer text holds `query` (case-insensitive), newest first, at most `limit` (1..100) chats.

**`uploadFactoryImage`** · `src/frontend/lib/client/api/factory.ts:54-57` · function · ×2 files · ×2 uses

```ts
export async function uploadFactoryImage(image: File): Promise<string>
```

Store an image for a task's request or message on the host, resolves to its absolute path.

**`writeArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:32-35` · function · ×2 files · ×2 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string, base?: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.
- With `base`, the text `content` was made from, changes the file got since are merged in; rejects with ApiError 409,
  without writing, when they touch the same lines
- Without `base` the file is overwritten whatever it holds

**`writeReference`** · `src/frontend/lib/client/api/references.ts:36-42` · function · ×2 files · ×2 uses

```ts
export async function writeReference(path: string, content: string, base: string | undefined): Promise<string>
```

Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it.

- Answers the text the source holds afterwards
- `base` is the text `content` was made from: changes the source got since are merged in; rejects with ApiError 409, without
  writing, when they cannot be
- Throws for a source that is no text document

**`zettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:15-17` · function · ×2 files · ×3 uses

```ts
export async function zettelkastenNote(name: string, signal?: AbortSignal): Promise<ZettelkastenNote>
```

**`ApiCredit`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-ApiCredit)

**`ApiError`** · `src/frontend/lib/client/api/index.ts:2` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/http/request.ts`](http/request.ts.md#interface-ApiError)

**`ChatSearchHit`** · `src/frontend/lib/client/api/chat.ts:99` · type · ×1 files · ×1 uses

```ts
export type ChatSearchHit
```

A chat holding the query, with its first matches.

**`ChatSearchMatch`** · `src/frontend/lib/client/api/chat.ts:96` · type · ×1 files · ×1 uses

```ts
export type ChatSearchMatch
```

One occurrence of the query: in the question or answer of the pair at `qaIndex`, the `ordinal`-th in that text.

**`ClaudeAccounts`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-ClaudeAccounts)

**`ClaudeAccounts`** · `src/frontend/lib/client/api/system.ts:12` · type · ×1 files · ×1 uses

```ts
export type ClaudeAccounts
```

**`Explanation`** · `src/frontend/lib/client/api/findings.ts:11` · type · ×1 files · ×1 uses

```ts
export type Explanation
```

**`FindingDetails`** · `src/frontend/lib/client/api/findings.ts:10` · type · ×1 files · ×3 uses

```ts
export type FindingDetails
```

**`LegacySessionItems`** · `src/frontend/lib/client/api/threads.ts:104-108` · interface · ×1 files · ×2 uses

```ts
export interface LegacySessionItems
```

**`Machine`** · `src/frontend/lib/client/api/system.ts:113` · type · ×1 files · ×12 uses

```ts
export type Machine
```

**`NewThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-NewThread)

**`PanelSection`** · `src/frontend/lib/client/api/findings.ts:15` · type · ×1 files · ×1 uses

```ts
export type PanelSection
```

A collapsed section, filled only when asked for.

**`PluginEntry`** · `src/frontend/lib/client/api/plugins.ts:5` · type · ×1 files · ×1 uses

```ts
export type PluginEntry
```

**`PreparedWorkbench`** · `src/frontend/lib/client/api/workbench.ts:7-10` · interface · ×1 files · ×2 uses

```ts
export interface PreparedWorkbench
```

**`RemoveTurnOptions`** · `src/frontend/lib/client/api/threads.ts:211-214` · interface · ×1 files · ×1 uses

```ts
export interface RemoveTurnOptions
```

**`ShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:9` · type · ×1 files · ×1 uses

```ts
export type ShareAccess
```

**`ShareTarget`** · `src/frontend/lib/client/api/shareLinks.ts:12` · type · ×1 files · ×2 uses

```ts
export type ShareTarget
```

One shareable resource of the owner: a document key or an asset path.

**`SharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:15` · type · ×1 files · ×1 uses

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

**`SignInQuestion`** · `src/frontend/lib/client/api/logins.ts:9` · type · ×1 files · ×1 uses

```ts
export type SignInQuestion
```

**`StoreItemIdentity`** · `src/frontend/lib/client/api/library.ts:11` · type · ×1 files · ×2 uses

```ts
export type StoreItemIdentity
```

What tells an item from every other, installed or not.

**`StoreItemKind`** · `src/frontend/lib/client/api/library.ts:9` · type · ×1 files · ×2 uses

```ts
export type StoreItemKind
```

**`ThreadItemsRange`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-ThreadItemsRange)

**`ThreadItemsRange`** · `src/frontend/lib/client/api/threads.ts:85-89` · interface · ×1 files · ×1 uses

```ts
export interface ThreadItemsRange
```

Which part of a transcript to read: the newest page, or the one before item `before`; it reaches back to item `since`, or with `whole` to the first.

**`ThreadWorkspaceChanges`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-ThreadWorkspaceChanges)

**`ThreadWorkspaceChanges`** · `src/frontend/lib/client/api/threadWorkspace.ts:9` · type · ×1 files · ×1 uses

```ts
export type ThreadWorkspaceChanges
```

The states that differ from the held ones, why a thread could not be read, and the threads to read one by one.

**`UsageReset`** · `src/frontend/lib/client/api/system.ts:19` · type · ×1 files · ×4 uses

```ts
export type UsageReset
```

**`VaultAccessEntry`** · `src/frontend/lib/client/api/vaultAccess.ts:5` · type · ×1 files · ×2 uses

```ts
export type VaultAccessEntry
```

**`ZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:8` · type · ×1 files · ×1 uses

```ts
export type ZettelkastenNote
```

A note with its Markdown text.

**`addDocument`** · `src/frontend/lib/client/api/documents.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function addDocument(slug: string, path: string): Promise<ProjectDocument>
```

**`addProjectCard`** · `src/frontend/lib/client/api/projects.ts:39-42` · function · ×1 files · ×1 uses

```ts
export async function addProjectCard(name: string, title: string, description: string = "", state: string = "backlog"): Promise<KanbanCard>
```

**`addRootFilesToProject`** · `src/frontend/lib/client/api/documents.ts:14-16` · function · ×1 files · ×1 uses

```ts
export async function addRootFilesToProject(slug: string, paths: string[]): Promise<ProjectDocument[]>
```

Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders expand to their valid files.

**`announceThread`** · `src/frontend/lib/client/api/threads.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function announceThread(thread: components["schemas"]["ExpectedThreadBody"]): Promise<void>
```

Have the backend prepare the thread the user is about to start; it answers before the preparation is done.

**`answerSignIn`** · `src/frontend/lib/client/api/logins.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function answerSignIn(flow: string, question: string, value: string): Promise<void>
```

Answer an open question; rejects with ApiError 409 when it is no longer open.

**`answerThreadDialog`** · `src/frontend/lib/client/api/threads.ts:206-209` · function · ×1 files · ×1 uses

```ts
export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void>
```

**`answerThreadSecret`** · `src/frontend/lib/client/api/threads.ts:287-292` · function · ×1 files · ×1 uses

```ts
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void>
```

Answer with a `bw://` or `op://` reference, which the backend resolves, or the literal value; rejects with ApiError 422 and the reason when refused.

**`approveThreadPasskey`** · `src/frontend/lib/client/api/threads.ts:295-298` · function · ×1 files · ×1 uses

```ts
export function approveThreadPasskey(threadId: ThreadId, requestId: string, approval: PasskeyApprovalAnswer): Promise<void>
```

Approve a passkey request; rejects with ApiError 422 and the reason when the vault cannot be used now.

**`archiveThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-archiveThread)

**`browseDirectories`** · `src/frontend/lib/client/api/fileroots.ts:60-62` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

**`buildLatex`** · `src/frontend/lib/client/api/latex.ts:6-8` · function · ×1 files · ×1 uses

```ts
export function buildLatex(path: string): Promise<LatexBuild>
```

Compile the `.tex` file at *path*. A TeX error resolves with `ok: false`, a missing TeX install rejects with ApiError 503.

**`callPluginAction`** · `src/frontend/lib/client/api/plugins.ts:18-21` · function · ×1 files · ×1 uses

```ts
export async function callPluginAction(slug: string, name: string, action: string, input: Record<string, unknown> = {}): Promise<unknown>
```

The JSON result of `action`; a failure rejects with an `ApiError` that carries the plugin's message.

**`cancelSignIn`** · `src/frontend/lib/client/api/logins.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function cancelSignIn(flow: string): Promise<void>
```

Resolves once the sign-in has ended; one cancelled at the last moment can still be `done`.

**`chooseTexRoot`** · `src/frontend/lib/client/api/latex.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function chooseTexRoot(path: string, root: string): Promise<TexProject>
```

Make *root* the root of the `.tex` at *path* by writing its `% !TEX root` line. Resolves to the project.

**`cloneFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function cloneFileRoot(url: string): Promise<void>
```

Clone an https or ssh git link into `~/git/<repository>` on the backend host and mount it.

**`createArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:38-41` · function · ×1 files · ×1 uses

```ts
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace>
```

Adds a source file exactly as named, empty: for writing `.c4` by hand.

**`createBranch`** · `src/frontend/lib/client/api/chat.ts:79-81` · function · ×1 files · ×1 uses

```ts
export async function createBranch(parentFile: string, branchMessageIdx: number): Promise<Schemas["CreatedBranch"]>
```

**`createChatStream`** · `src/frontend/lib/client/api/chat.ts:12-22` · function · ×1 files · ×1 uses

```ts
export function createChatStream({ tools, tool_options, reasoning_effort, ...fields }: ChatRequest): SSEStreamResult
```

Stream the model's answer. Tool options are sent only when a tool is offered.

**`createOCRStream`** · `src/frontend/lib/client/api/system.ts:95-100` · function · ×1 files · ×1 uses

```ts
export function createOCRStream(
  imgBase64: string,
  model?: string
): SSEStreamResult
```

**`createProject`** · `src/frontend/lib/client/api/projects.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function createProject(name: string): Promise<ProjectData>
```

**`createPrompt`** · `src/frontend/lib/client/api/models.ts:50-52` · function · ×1 files · ×1 uses

```ts
export async function createPrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Store the new prompt `slug`, rejected with 409 when the slug is taken.

**`createScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function createScheduledTask(task: TaskDefinition): Promise<ScheduledTask>
```

**`createShare`** · `src/frontend/lib/client/api/shareLinks.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function createShare(target: ShareTarget): Promise<{ secret: string; access: ShareAccess }>
```

Issue the target's link secret, replacing any previous link. The backend never shows it again.

**`createTexProjectFile`** · `src/frontend/lib/client/api/latex.ts:41-44` · function · ×1 files · ×1 uses

```ts
export async function createTexProjectFile(folder: string, name: string): Promise<string>
```

Create file *name* in LaTeX project *folder*, a `.tex` starts with its `% !TEX root` line. Resolves to its path.

**`createWorkbenchDocument`** · `src/frontend/lib/client/api/workbench.ts:22-25` · function · ×1 files · ×1 uses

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

**`declineThreadSecret`** · `src/frontend/lib/client/api/threads.ts:300-303` · function · ×1 files · ×1 uses

```ts
export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void>
```

**`deleteArchitectureSources`** · `src/frontend/lib/client/api/architecture.ts:44-47` · function · ×1 files · ×1 uses

```ts
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace>
```

Deletes the files together, rejected while the remaining files still use what they declare.

**`deleteProject`** · `src/frontend/lib/client/api/projects.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteProject(name: string): Promise<void>
```

**`deleteProjectCard`** · `src/frontend/lib/client/api/projects.ts:49-52` · function · ×1 files · ×1 uses

```ts
export async function deleteProjectCard(name: string, cardId: string): Promise<void>
```

**`deletePrompt`** · `src/frontend/lib/client/api/models.ts:59-61` · function · ×1 files · ×1 uses

```ts
export async function deletePrompt(slug: string): Promise<void>
```

**`deleteScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:27-29` · function · ×1 files · ×1 uses

```ts
export async function deleteScheduledTask(taskId: string): Promise<void>
```

**`deleteThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-deleteThread)

**`deleteWorktreeBranch`** · `src/frontend/lib/client/api/git.ts:27-30` · function · ×1 files · ×1 uses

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

**`dismissFindings`** · `src/frontend/lib/client/api/findings.ts:34-36` · function · ×1 files · ×1 uses

```ts
export async function dismissFindings(repo: string, findings: readonly FindingRef[], reason: string): Promise<void>
```

**`editTopics`** · `src/frontend/lib/client/api/memory.ts:16-19` · function · ×1 files · ×1 uses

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

**`fetchAgents`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](api/pi.ts.md#interface-fetchAgents)

**`fetchAgents`** · `src/frontend/lib/client/api/pi.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function fetchAgents(signal?: AbortSignal): Promise<AgentChoice[]>
```

The agents a new thread can start with, the user's own first.

**`fetchBackendConfig`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchBackendConfig)

**`fetchBackendConfig`** · `src/frontend/lib/client/api/system.ts:65-67` · function · ×1 files · ×1 uses

```ts
export async function fetchBackendConfig(signal?: AbortSignal): Promise<BackendConfig>
```

**`fetchBranchMeta`** · `src/frontend/lib/client/api/chat.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function fetchBranchMeta(signal?: AbortSignal): Promise<Record<string, BranchMeta>>
```

**`fetchBranchMeta`** · `src/frontend/lib/client/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-fetchBranchMeta)

**`fetchChatSkills`** · `src/frontend/lib/client/api/chat.ts:25-27` · function · ×1 files · ×1 uses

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

**`fetchClaudeAccounts`** · `src/frontend/lib/client/api/system.ts:15-17` · function · ×1 files · ×1 uses

```ts
export async function fetchClaudeAccounts(signal?: AbortSignal): Promise<ClaudeAccounts>
```

The Claude subscriptions Pi can use: the one it uses now and the others. Host-access logins only.

**`fetchClaudeApiKeys`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchClaudeApiKeys)

**`fetchClaudeApiKeys`** · `src/frontend/lib/client/api/system.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function fetchClaudeApiKeys(signal?: AbortSignal): Promise<ApiCredit[]>
```

The Claude accounts with an API key and an estimate of what is left of their credits, never the keys.

**`fetchHarnesses`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchHarnesses)

**`fetchHarnesses`** · `src/frontend/lib/client/api/threads.ts:36-38` · function · ×1 files · ×1 uses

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

**`fetchLogins`** · `src/frontend/lib/client/api/logins.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function fetchLogins(kind: string, signal?: AbortSignal): Promise<Login[]>
```

What can be signed in to, of one `kind` such as `provider`.

**`fetchMachineStatuses`** · `src/frontend/lib/client/api/system.ts:136-138` · function · ×1 files · ×1 uses

```ts
export async function fetchMachineStatuses(): Promise<MachineStatus[]>
```

Asks every machine now; takes seconds when one does not answer.

**`fetchMachines`** · `src/frontend/lib/client/api/system.ts:126-128` · function · ×1 files · ×1 uses

```ts
export async function fetchMachines(): Promise<Machine[]>
```

The machines whose compute agents may use.

**`fetchModels`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchModels)

**`fetchPiCatalog`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchPiCatalog)

**`fetchPiFiles`** · `src/frontend/lib/client/api/pi.ts:24-27` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked.

**`fetchPiPackages`** · `src/frontend/lib/client/api/pi.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

**`fetchPlotFigure`** · `src/frontend/lib/client/api/chat.ts:30-32` · function · ×1 files · ×1 uses

```ts
export async function fetchPlotFigure(assetPath: string): Promise<PlotFigure>
```

The figure of a plot stored as the sandbox file `assetPath`, which never changes.

**`fetchPreviewModels`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchPreviewModels)

**`fetchPreviewModels`** · `src/frontend/lib/client/api/system.ts:56-58` · function · ×1 files · ×1 uses

```ts
export async function fetchPreviewModels(signal?: AbortSignal): Promise<PreviewModels | null>
```

What this preview's model calls run on, as gateway ids; null outside a preview.

**`fetchPromptBlocks`** · `src/frontend/lib/client/api/models.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptBlocks(): Promise<Record<string, string>>
```

**`fetchPromptList`** · `src/frontend/lib/client/api/models.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptList(): Promise<PromptMeta[]>
```

**`fetchPromptRaw`** · `src/frontend/lib/client/api/models.ts:45-47` · function · ×1 files · ×1 uses

```ts
export async function fetchPromptRaw(slug: string): Promise<{ slug: string; content: string }>
```

**`fetchPrompts`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchPrompts)

**`fetchProviderUsage`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](api/system.ts.md#interface-fetchProviderUsage)

**`fetchProviderUsage`** · `src/frontend/lib/client/api/system.ts:8-10` · function · ×1 files · ×1 uses

```ts
export async function fetchProviderUsage(refresh = false): Promise<{ reports: ProviderUsageReport[] }>
```

Subscription usage per Pi login; `refresh` asks the providers instead of answering a value up to a minute old.

**`fetchReasoningLevels`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](api/models.ts.md#interface-fetchReasoningLevels)

**`fetchReasoningLevels`** · `src/frontend/lib/client/api/models.ts:9-11` · function · ×1 files · ×1 uses

```ts
export async function fetchReasoningLevels(model: string, signal?: AbortSignal): Promise<ReasoningLevels>
```

**`fetchRootDiffContent`** · `src/frontend/lib/client/api/git.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }>
```

**`fetchRootFileDiff`** · `src/frontend/lib/client/api/git.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function fetchRootFileDiff(root: string, path: string): Promise<components["schemas"]["FileDiffResponse"]>
```

Unified patch of one changed file, `supported` is false for binary or oversized files.

**`fetchScheduledTasks`** · `src/frontend/lib/client/api/schedules.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function fetchScheduledTasks(signal?: AbortSignal): Promise<ScheduledTask[]>
```

**`fetchSideQuestions`** · `src/frontend/lib/client/api/threads.ts:260-262` · function · ×1 files · ×1 uses

```ts
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]>
```

The thread's side-question forks, oldest first.

**`fetchSignIn`** · `src/frontend/lib/client/api/logins.ts:22-24` · function · ×1 files · ×2 uses

```ts
export async function fetchSignIn(flow: string, signal?: AbortSignal): Promise<SignInFlow>
```

The state of a running sign-in; no event announces a change, so ask again.

**`fetchSkills`** · `src/frontend/lib/client/api/threads.ts:198-200` · function · ×1 files · ×1 uses

```ts
export function fetchSkills(): Promise<SkillSummary[]>
```

The user's skill library; it belongs to no thread.

**`fetchStoreItem`** · `src/frontend/lib/client/api/library.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function fetchStoreItem({ kind, catalogue, entry }: StoreItemIdentity, signal?: AbortSignal): Promise<StoreItemDetail>
```

An item that is not installed is downloaded first, which can take over a minute; ApiError 503 when it takes too long.

**`fetchStoreItems`** · `src/frontend/lib/client/api/library.ts:14-18` · function · ×1 files · ×1 uses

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

**`fetchThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThread)

**`fetchThreadConfiguration`** · `src/frontend/lib/client/api/threads.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function fetchThreadConfiguration(threadId: ThreadId): Promise<ThreadConfiguration>
```

What the thread runs on now; rejects with ApiError 404 or 400 once its agent was deleted or became invalid.

**`fetchThreadContextBreakdown`** · `src/frontend/lib/client/api/threads.ts:244-246` · function · ×1 files · ×1 uses

```ts
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown>
```

Where the thread's context tokens go; rejects with ApiError 409 when the harness cannot tell.

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadContextUsage)

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/threads.ts:274-276` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadContextUsage(threadId: ThreadId): Promise<ContextUsage>
```

**`fetchThreadPending`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadPending)

**`fetchThreadPending`** · `src/frontend/lib/client/api/threads.ts:227-229` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPending(threadId: ThreadId): Promise<PendingMessage[]>
```

The messages waiting for delivery, oldest first; rejects with ApiError 409 when the harness has neither steer nor queue.

**`fetchThreadPlot`** · `src/frontend/lib/client/api/threads.ts:322-325` · function · ×1 files · ×1 uses

```ts
export function fetchThreadPlot(threadId: ThreadId, callId: string): Promise<PlotFigure>
```

The figure of a plot the thread's agent showed, by the id of its part.

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadSecrets)

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/threads.ts:279-282` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]>
```

The thread's open secret requests, oldest first.

**`fetchThreadToolStatus`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadToolStatus)

**`fetchThreadToolStatus`** · `src/frontend/lib/client/api/threads.ts:249-252` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadToolStatus(threadId: ThreadId, signal?: AbortSignal): Promise<ToolStatusLine[]>
```

The tool-server status lines set now on the thread.

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadUiParts)

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/threads.ts:306-309` · function · ×1 files · ×1 uses

```ts
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]>
```

The thread's UI-only tool output, oldest first.

**`fetchThreadUsage`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreadUsage)

**`fetchThreadUsage`** · `src/frontend/lib/client/api/threads.ts:311-313` · function · ×1 files · ×1 uses

```ts
export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage>
```

**`fetchThreads`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-fetchThreads)

**`fetchThreads`** · `src/frontend/lib/client/api/threads.ts:56-58` · function · ×1 files · ×1 uses

```ts
export function fetchThreads(threadIds?: ThreadId[], signal?: AbortSignal): Promise<ThreadSummary[]>
```

Every listed thread, or only `threadIds`; one the list does not show is left out of the answer.

**`fetchToolOutput`** · `src/frontend/lib/client/api/threads.ts:99-102` · function · ×1 files · ×1 uses

```ts
export async function fetchToolOutput(threadId: ThreadId, callId: string): Promise<string>
```

The whole text of a tool output that the items carry shortened.

**`fetchUsageReport`** · `src/frontend/lib/client/api/threads.ts:265-272` · function · ×1 files · ×1 uses

```ts
export async function fetchUsageReport(
  range: UsageTimeRange,
  granularity: UsageGranularity,
  { refresh = false, signal }: { refresh?: boolean, signal?: AbortSignal } = {},
): Promise<UsageReport>
```

The usage dashboard's report; `refresh` counts sessions that changed since the last refresh too.

**`fetchUserSettings`** · `src/frontend/lib/client/api/system.ts:86-88` · function · ×1 files · ×1 uses

```ts
export async function fetchUserSettings(): Promise<UserSettingsData>
```

The signed-in user's settings; unset ones are absent.

**`fetchVaultAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:7-9` · function · ×1 files · ×2 uses

```ts
export function fetchVaultAccess(): Promise<VaultAccessEntry[]>
```

**`fetchWorkbenchChats`** · `src/frontend/lib/client/api/workbench.ts:90-93` · function · ×1 files · ×1 uses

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

**`fileRootTree`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-fileRootTree)

**`fileRootsEnabled`** · `src/frontend/lib/client/api/fileroots.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function fileRootsEnabled(signal?: AbortSignal): Promise<{ enabled: boolean }>
```

Whether any file root is mounted, without listing its files.

**`fileRootsEnabled`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md#interface-fileRootsEnabled)

**`fileViewerRawETag`** · `src/frontend/lib/client/api/fileroots.ts:87-91` · function · ×1 files · ×1 uses

```ts
export async function fileViewerRawETag(path: string): Promise<string | null>
```

The ETag of the file's raw bytes, asked for with only the first of them; null when the answer names none.

**`findSlideEnd`** · `src/frontend/lib/client/api/latex.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function findSlideEnd(root: string, page: number): Promise<SynctexSource>
```

The source line where a new slide after the one on 1-based *page* goes. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots.

**`findSynctexView`** · `src/frontend/lib/client/api/latex.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function findSynctexView(root: string, file: string, line: number): Promise<SynctexView>
```

The spot of 1-based *line* of *file* in the PDF built from *root*. Rejects with ApiError 404 when there is none, 403 for a file outside the file roots, 503 without `synctex`.

**`getFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function getFactoryPreview(id: string): Promise<FactoryPreview | null>
```

The task's preview, null when none was started.

**`getFactoryTaskDiff`** · `src/frontend/lib/client/api/factory.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function getFactoryTaskDiff(id: string, since: DiffStart): Promise<BranchChanges>
```

The task's code changes against its target branch or the commit it started on.

**`installConnectorAt`** · `src/frontend/lib/client/api/library.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function installConnectorAt(url: string, name?: string): Promise<StoreItemDetail>
```

Install the MCP server that answers at `url`.

**`installStoreItem`** · `src/frontend/lib/client/api/library.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function installStoreItem({ kind, catalogue, entry }: StoreItemIdentity): Promise<StoreItemDetail>
```

Install the item, or update it to its present version; as slow as `fetchStoreItem`.

**`isBackendReachable`** · `src/frontend/lib/client/api/system.ts:72-81` · function · ×1 files · ×1 uses

```ts
export async function isBackendReachable(): Promise<boolean>
```

Whether the backend and its database answer requests right now; never rejects.

**`keepLocalFile`** · `src/frontend/lib/client/api/uploads.ts:39-48` · function · ×1 files · ×1 uses

```ts
export function keepLocalFile(url: string, file: File): void
```

Show and read the attachment at `url` from `file` from now on.

**`keepThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Count the running preview as used, so the backend does not stop it as idle; starts nothing.

**`landThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Land the thread's workspace on its target branch.

**`listAllDocuments`** · `src/frontend/lib/client/api/documents.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function listAllDocuments(): Promise<ProjectDocument[]>
```

**`listAllDocuments`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-listAllDocuments)

**`listChatHistories`** · `src/frontend/lib/client/api/chat.ts:39-41` · function · ×1 files · ×1 uses

```ts
export async function listChatHistories(signal?: AbortSignal): Promise<ChatHistoriesResponse>
```

**`listChatHistories`** · `src/frontend/lib/client/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md#interface-listChatHistories)

**`listDecided`** · `src/frontend/lib/client/api/decisions.ts:6-9` · function · ×1 files · ×1 uses

```ts
export async function listDecided(origin: string): Promise<DecidedEntry[]>
```

The factory's decisions of the session `origin`, newest first.

**`listDecided`** · `src/frontend/lib/client/api/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](api/decisions.ts.md#interface-listDecided)

**`listNotes`** · `src/frontend/lib/client/api/documents.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function listNotes(signal?: AbortSignal): Promise<ProjectDocument[]>
```

**`listNotes`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-listNotes)

**`listPlugins`** · `src/frontend/lib/client/api/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](api/plugins.ts.md#interface-listPlugins)

**`listPlugins`** · `src/frontend/lib/client/api/plugins.ts:9-11` · function · ×1 files · ×1 uses

```ts
export async function listPlugins(signal?: AbortSignal): Promise<Record<string, PluginEntry[]>>
```

The plugins of every project that has one, by project slug.

**`listProjectDocuments`** · `src/frontend/lib/client/api/documents.ts:18-20` · function · ×1 files · ×1 uses

```ts
export async function listProjectDocuments(slug: string, signal?: AbortSignal): Promise<ProjectDocument[]>
```

**`listProjectDocuments`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](api/documents.ts.md#interface-listProjectDocuments)

**`listProjects`** · `src/frontend/lib/client/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](api/projects.ts.md#interface-listProjects)

**`listProjects`** · `src/frontend/lib/client/api/projects.ts:11-14` · function · ×1 files · ×1 uses

```ts
export async function listProjects(signal?: AbortSignal): Promise<ProjectListItem[]>
```

**`loadCanvasSnapshot`** · `src/frontend/lib/client/api/canvases.ts:41-46` · function · ×1 files · ×1 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

The canvas and its `revision`, from which the change stream can go on without a gap.

**`loadLatexTemplates`** · `src/frontend/lib/client/api/latex.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function loadLatexTemplates(root: string): Promise<LatexTemplates>
```

The template set of the LaTeX root at absolute *root*, `theme` null when it is not a presentation.

**`loadPluginPage`** · `src/frontend/lib/client/api/plugins.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function loadPluginPage(slug: string, name: string, signal?: AbortSignal): Promise<PluginPage>
```

**`loadProject`** · `src/frontend/lib/client/api/projects.ts:19-21` · function · ×1 files · ×1 uses

```ts
export async function loadProject(name: string): Promise<ProjectData>
```

**`loadTemplateSets`** · `src/frontend/lib/client/api/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](api/latex.ts.md#interface-loadTemplateSets)

**`loadTemplateSets`** · `src/frontend/lib/client/api/latex.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function loadTemplateSets(): Promise<TemplateSetInfo[]>
```

The template sets a new presentation can start from.

**`localFile`** · `src/frontend/lib/client/api/uploads.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function localFile(url: string): File | undefined
```

The file this page uploaded as the attachment at `url`, undefined once it is no longer kept.

**`markThreadReadNow`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-markThreadReadNow)

**`markThreadReadNow`** · `src/frontend/lib/client/api/threads.ts:176-178` · function · ×1 files · ×1 uses

```ts
export function markThreadReadNow(threadId: ThreadId): Promise<void>
```

**`mergeBranch`** · `src/frontend/lib/client/api/chat.ts:83-85` · function · ×1 files · ×1 uses

```ts
export async function mergeBranch(childFile: string): Promise<void>
```

**`moveHistoryItem`** · `src/frontend/lib/client/api/chat.ts:75-77` · function · ×1 files · ×1 uses

```ts
export async function moveHistoryItem(filename: string, targetDir: string): Promise<Schemas["MovedChat"]>
```

**`moveProjectCard`** · `src/frontend/lib/client/api/projects.ts:44-47` · function · ×1 files · ×1 uses

```ts
export async function moveProjectCard(name: string, cardId: string, state: string): Promise<KanbanCard>
```

**`moveZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function moveZettelkastenNote(name: string, folder: string): Promise<void>
```

Move a note into `folder`, "" for unsorted.

**`objectUrlOf`** · `src/frontend/lib/client/api/uploads.ts:22-28` · function · ×1 files · ×1 uses

```ts
export function objectUrlOf(file: File): string
```

The `blob:` URL of `file`, the same one until `releaseObjectUrl`.

**`openDefaultWorktree`** · `src/frontend/lib/client/api/git.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function openDefaultWorktree(root: string): Promise<RootFile>
```

Open the inferred default branch without pulling or switching the main checkout.

**`openPdfAnnotations`** · `src/frontend/lib/client/api/canvases.ts:7-10` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

**`openWorkbenchChat`** · `src/frontend/lib/client/api/workbench.ts:80-87` · function · ×1 files · ×4 uses

```ts
export async function openWorkbenchChat({ path, threadId, new: fresh = false, model }: { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }): Promise<OpenedWorkbenchChat>
```

Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.

- *threadId* resumes that thread, *new* starts one, otherwise the active thread resumes (a new one without)
- *model* applies to a new thread only (none: the role's defaults), a resumed one keeps its own

**`overruleDecided`** · `src/frontend/lib/client/api/decisions.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function overruleDecided(overrule: OverruleRequest): Promise<DecidedEntry>
```

Overrule a decision and tell its decider. Rejects with ApiError 409 once overruled.

**`pastePiVideo`** · `src/frontend/lib/client/api/pi.ts:33-36` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to the path that follows `@`.
Absolute, as the session may work in a worktree of that folder; relative where a space would end the mention early.

**`pickPreviewModel`** · `src/frontend/lib/client/api/system.ts:61-63` · function · ×1 files · ×1 uses

```ts
export async function pickPreviewModel(model: string): Promise<PreviewModels>
```

Let this preview run `model`, a stored selector. Only for a pick in a model menu.

**`pinThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-pinThread)

**`pinThread`** · `src/frontend/lib/client/api/threads.ts:172-174` · function · ×1 files · ×1 uses

```ts
export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void>
```

**`postTaskQuestion`** · `src/frontend/lib/client/api/factory.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function postTaskQuestion(id: string): Promise<ThreadSummary>
```

A hidden thread that reads the task's folder, for a question about its changes; the caller deletes it.

**`postThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-postThread)

**`postThread`** · `src/frontend/lib/client/api/threads.ts:60-62` · function · ×1 files · ×1 uses

```ts
export function postThread(thread: NewThread): Promise<ThreadSummary>
```

**`promoteToTexProject`** · `src/frontend/lib/client/api/latex.ts:47-50` · function · ×1 files · ×1 uses

```ts
export async function promoteToTexProject(slug: string, path: string): Promise<string>
```

Turn project *slug*'s workbench `.tex` at *path* into its LaTeX project folder entry. Resolves to the folder.

**`putThreadModel`** · `src/frontend/lib/client/api/threads.ts:168-170` · function · ×1 files · ×1 uses

```ts
export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void>
```

**`readArchitecture`** · `src/frontend/lib/client/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](api/architecture.ts.md#interface-readArchitecture)

**`readFileRootRendered`** · `src/frontend/lib/client/api/fileroots.ts:64-67` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

**`readFindingDetails`** · `src/frontend/lib/client/api/findings.ts:28-32` · function · ×1 files · ×1 uses

```ts
export async function readFindingDetails(repo: string, findings: readonly FindingRef[]): Promise<FindingDetails[]>
```

The details of `findings` in the order asked.

**`readFindingsPanel`** · `src/frontend/lib/client/api/findings.ts:18-25` · function · ×1 files · ×1 uses

```ts
export async function readFindingsPanel(
  repo: string,
  request: { sessions?: readonly string[]; exploration?: string; open?: readonly PanelSection[] },
): Promise<FindingsPanel>
```

With `sessions` narrowed to the findings these agent sessions saw; `open` names the collapsed sections to fill.

**`readRepoMapGraph`** · `src/frontend/lib/client/api/repoMap.ts:22-23` · constant · ×1 files · ×1 uses

```ts
export const readRepoMapGraph
```

**`readRepoMapPage`** · `src/frontend/lib/client/api/repoMap.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function readRepoMapPage(repository: string, nodeId: string): Promise<NodePage>
```

**`readRepoMapSearchIndex`** · `src/frontend/lib/client/api/repoMap.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function readRepoMapSearchIndex(repository: string): Promise<SearchIndex>
```

**`readShareAccess`** · `src/frontend/lib/client/api/shareLinks.ts:21-24` · function · ×1 files · ×1 uses

```ts
export async function readShareAccess(target: ShareTarget): Promise<ShareAccess | null>
```

What the target's live link allows, null without one.

**`readSharedResource`** · `src/frontend/lib/client/api/shareLinks.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function readSharedResource(secret: string): Promise<SharedResource>
```

**`readSubagentReport`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readSubagentReport)

**`readSubagentReport`** · `src/frontend/lib/client/api/threadWorkspace.ts:40-43` · function · ×1 files · ×1 uses

```ts
export function readSubagentReport(threadId: ThreadId, subagentId: string, signal?: AbortSignal): Promise<SubagentReport>
```

**`readSubagentThreads`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readSubagentThreads)

**`readSubagentThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function readSubagentThreads(signal?: AbortSignal): Promise<ThreadId[]>
```

The ids of the user's threads whose background subagents still work, also while the thread itself is idle.

**`readThreadSubagents`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readThreadSubagents)

**`readThreadSubagents`** · `src/frontend/lib/client/api/threadWorkspace.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function readThreadSubagents(threadId: ThreadId, signal?: AbortSignal): Promise<Subagent[]>
```

The subagents the thread started, oldest first, ended ones included.

**`readThreadWorkspace`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readThreadWorkspace)

**`readThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:14-16` · function · ×1 files · ×3 uses

```ts
export function readThreadWorkspace(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadWorkspaceState>
```

The thread's workspace and its preview's status; never starts a preview.

**`readThreadWorkspaceChanges`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readThreadWorkspaceChanges)

**`readThreadWorkspaceChanges`** · `src/frontend/lib/client/api/threadWorkspace.ts:19-23` · function · ×1 files · ×1 uses

```ts
export function readThreadWorkspaceChanges(versions: Record<ThreadId, string | null>, signal?: AbortSignal): Promise<ThreadWorkspaceChanges>
```

Read the workspaces of many threads; `versions` names by thread the version of the state the caller holds, null for an unknown one.

**`readTopic`** · `src/frontend/lib/client/api/memory.ts:11-13` · function · ×1 files · ×1 uses

```ts
export async function readTopic(path: string): Promise<Topic>
```

A topic with its facts.

**`readUnmergedThreads`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](api/threadWorkspace.ts.md#interface-readUnmergedThreads)

**`readUnmergedThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:26-28` · function · ×1 files · ×2 uses

```ts
export function readUnmergedThreads(signal?: AbortSignal, threadId?: ThreadId): Promise<ThreadId[]>
```

The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included; `threadId` asks for that one alone.

**`releaseObjectUrl`** · `src/frontend/lib/client/api/uploads.ts:31-36` · function · ×1 files · ×1 uses

```ts
export function releaseObjectUrl(file: File): void
```

Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`).

**`removeClaudeAccount`** · `src/frontend/lib/client/api/system.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeAccount(account: string): Promise<void>
```

Forget a subscription Pi does not use now.

**`removeClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:49-51` · function · ×1 files · ×1 uses

```ts
export async function removeClaudeApiKey(account: string): Promise<void>
```

**`removeFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<void>
```

**`removeStoreItem`** · `src/frontend/lib/client/api/library.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function removeStoreItem(installedId: string): Promise<void>
```

**`removeThreadTurn`** · `src/frontend/lib/client/api/threads.ts:220-224` · function · ×1 files · ×1 uses

```ts
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]>
```

Remove `turn` and every later turn; answers them, oldest first. Rejects with ApiError 409 while a turn runs.
No event announces the removed items: read the items again afterwards.

**`removeVaultAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:20-22` · function · ×1 files · ×2 uses

```ts
export function removeVaultAccess({ kind, name }: VaultAccessEntry): Promise<void>
```

Take the entry from agents on every host; the password manager keeps its item.

**`removeWorktree`** · `src/frontend/lib/client/api/git.ts:22-24` · function · ×1 files · ×2 uses

```ts
export async function removeWorktree(root: string, path: string, force = false): Promise<void>
```

Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off.

**`renameProject`** · `src/frontend/lib/client/api/projects.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function renameProject(slug: string, name: string): Promise<{ name: string; slug: string; archived: boolean }>
```

**`renameThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-renameThread)

**`renameThread`** · `src/frontend/lib/client/api/threads.ts:180-182` · function · ×1 files · ×1 uses

```ts
export function renameThread(threadId: ThreadId, title: string): Promise<void>
```

**`renameThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:60-62` · function · ×1 files · ×1 uses

```ts
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState>
```

Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed.

**`renameZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function renameZettelkastenFolder(folder: string, to: string): Promise<void>
```

**`reopenFindings`** · `src/frontend/lib/client/api/findings.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(repo: string, findings: readonly FindingRef[]): Promise<void>
```

**`replaceScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function replaceScheduledTask(taskId: string, task: TaskDefinition): Promise<ScheduledTask>
```

**`resetProviderUsage`** · `src/frontend/lib/client/api/system.ts:22-25` · function · ×1 files · ×1 uses

```ts
export async function resetProviderUsage(account: string, grantId: string, requestId: string): Promise<string>
```

Spend a banked rate-limit reset of `account`, which Pi must still use; a repeated `requestId` spends it once.

**`reviewThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

**`revokeShare`** · `src/frontend/lib/client/api/shareLinks.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function revokeShare(target: ShareTarget): Promise<void>
```

**`runScheduledTask`** · `src/frontend/lib/client/api/schedules.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function runScheduledTask(taskId: string): Promise<ScheduledTask>
```

**`saveAllowedSecret`** · `src/frontend/lib/client/api/vaultAccess.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function saveAllowedSecret(name: string, reference: string): Promise<void>
```

**`saveClaudeApiKey`** · `src/frontend/lib/client/api/system.ts:45-47` · function · ×1 files · ×1 uses

```ts
export async function saveClaudeApiKey(account: string, key: string, monthlyUsd: number, renewalDay: number): Promise<void>
```

Store or replace the API key of `account`; its credit of `monthlyUsd` renews on `renewalDay` of each month.

**`saveMachines`** · `src/frontend/lib/client/api/system.ts:131-133` · function · ×1 files · ×1 uses

```ts
export async function saveMachines(machines: Machine[]): Promise<Machine[]>
```

Replace the whole list.

**`saveModelDefaults`** · `src/frontend/lib/client/api/models.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function saveModelDefaults(defaults: ModelDefaults): Promise<ModelsResponse>
```

**`saveModelProviders`** · `src/frontend/lib/client/api/models.ts:13-18` · function · ×1 files · ×1 uses

```ts
export async function saveModelProviders(providers: ModelProvider[]): Promise<ModelsResponse>
```

**`saveModelTabOrder`** · `src/frontend/lib/client/api/models.ts:20-22` · function · ×1 files · ×1 uses

```ts
export async function saveModelTabOrder(order: string[]): Promise<ModelsResponse>
```

**`savePasskeyAccess`** · `src/frontend/lib/client/api/vaultAccess.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function savePasskeyAccess(site: string, isAlwaysAllowed: boolean): Promise<void>
```

**`savePrompt`** · `src/frontend/lib/client/api/models.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function savePrompt(slug: string, content: string): Promise<{ slug: string; name: string }>
```

Save the prompt `slug`, over the stored one when it exists.

**`savePromptOrder`** · `src/frontend/lib/client/api/models.ts:63-65` · function · ×1 files · ×1 uses

```ts
export async function savePromptOrder(order: string[]): Promise<void>
```

**`searchRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:15-18` · function · ×1 files · ×2 uses

```ts
export async function searchRootFiles(query: string, folder: string | null, signal?: AbortSignal): Promise<RootFile[]>
```

The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the next search.

**`searchThreads`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-searchThreads)

**`searchThreads`** · `src/frontend/lib/client/api/threads.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

**`selectThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:65-68` · function · ×1 files · ×2 uses

```ts
export function selectThreadPreview(threadId: ThreadId, hasFreshData = false): Promise<ThreadWorkspaceState>
```

Start the preview of the thread's workspace because the user opens it; `hasFreshData` restarts it on a new copy of the development data.

**`sendPageRecords`** · `src/frontend/lib/client/api/perf.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function sendPageRecords(records: PageRecord[], isAgent: boolean, { keepalive = false } = {}): Promise<void>
```

Store 1 to 200 `records`, all refused when one is invalid. `isAgent`: an agent's browser measured them. `keepalive` outlives the page, up to 64 KiB.

**`setProjectArchived`** · `src/frontend/lib/client/api/projects.ts:31-33` · function · ×1 files · ×1 uses

```ts
export async function setProjectArchived(slug: string, archived: boolean): Promise<void>
```

**`shareLinkUrl`** · `src/frontend/lib/client/api/shareLinks.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function shareLinkUrl(secret: string): string
```

The page opening a link. The secret rides in the fragment, which browsers never send to the page's host.

**`sharedCanvasEndpoint`** · `src/frontend/lib/client/api/shareLinks.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function sharedCanvasEndpoint(secret: string): CanvasEndpoint
```

**`sharedContentUrl`** · `src/frontend/lib/client/api/shareLinks.ts:39-41` · function · ×1 files · ×1 uses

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

**`startFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function startFactoryPreview(id: string): Promise<FactoryPreview>
```

**`startFindingsCleanUp`** · `src/frontend/lib/client/api/findings.ts:42-44` · function · ×1 files · ×1 uses

```ts
export async function startFindingsCleanUp(repo: string): Promise<void>
```

**`startKernel`** · `src/frontend/lib/client/api/jupyter.ts:11-13` · function · ×1 files · ×2 uses

```ts
export function startKernel(path: string, name: string): Promise<RunningKernel>
```

Start (or reuse, same name) the kernel of the notebook at `path`. Another name replaces the running one.

**`startRedeploy`** · `src/frontend/lib/client/api/system.ts:109-111` · function · ×1 files · ×1 uses

```ts
export async function startRedeploy(): Promise<void>
```

Start the production redeploy, the backend restarts shortly after. Host-access logins only.

**`startSignIn`** · `src/frontend/lib/client/api/logins.ts:17-19` · function · ×1 files · ×1 uses

```ts
export async function startSignIn(login: string, method: LoginMethod): Promise<SignInFlow>
```

Start a sign-in, which cancels a running one of the same login. It asks nothing yet: read it again for its questions.

**`steerThreadMessage`** · `src/frontend/lib/client/api/threads.ts:238-241` · function · ×1 files · ×1 uses

```ts
export function steerThreadMessage(threadId: ThreadId, messageId: string): Promise<void>
```

Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`.

**`stopFactoryPreview`** · `src/frontend/lib/client/api/factory.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function stopFactoryPreview(id: string): Promise<FactoryPreview>
```

**`stopThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Stop the preview until the user or the agent opens it again.

**`storeWorkbenchDiagram`** · `src/frontend/lib/client/api/workbench.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchDiagram(path: string, name: string, drawing: { svg: string; width: number; height: number }): Promise<StoredImage>
```

Store a diagram's drawing as PDF next to the LaTeX file at *path*, its file named after *name*.

**`storeWorkbenchImage`** · `src/frontend/lib/client/api/workbench.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage>
```

Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert.

**`storeWorkbenchPlot`** · `src/frontend/lib/client/api/workbench.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function storeWorkbenchPlot(path: string, plot: string): Promise<StoredImage>
```

Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown.

**`storeZettelkastenPlot`** · `src/frontend/lib/client/api/zettelkasten.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function storeZettelkastenPlot(plot: string): Promise<string>
```

Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them.

**`submitCanvasMutations`** · `src/frontend/lib/client/api/canvases.ts:49-51` · function · ×1 files · ×1 uses

```ts
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }>
```

Resolves with the revision holding these mutations; the stream delivers their content.

**`switchClaudeAccount`** · `src/frontend/lib/client/api/system.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function switchClaudeAccount(account: string): Promise<void>
```

Have Pi use another subscription, on every host and in running threads too.

**`takeBackThreadMessage`** · `src/frontend/lib/client/api/threads.ts:232-235` · function · ×1 files · ×1 uses

```ts
export function takeBackThreadMessage(threadId: ThreadId, messageId: string): Promise<TakenBackMessage>
```

Take a waiting message off the queue and answer its content; rejects with ApiError 409 once the agent is taking it, 404 once it is gone.

**`threadImageUrl`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-threadImageUrl)

**`threadImageUrl`** · `src/frontend/lib/client/api/threads.ts:26-29` · function · ×1 files · ×1 uses

```ts
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string
```

URL of an image a transcript item refers to, usable as an `<img>` src.

**`threadThumbnailUrl`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md#interface-threadThumbnailUrl)

**`threadThumbnailUrl`** · `src/frontend/lib/client/api/threads.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function threadThumbnailUrl(imageUrl: string): string
```

URL of a small preview of the engine's image at `imageUrl` (`threadImageUrl`), sharp up to 200 CSS px at a phone's density.

**`topicTree`** · `src/frontend/lib/client/api/memory.ts:6-8` · function · ×1 files · ×1 uses

```ts
export async function topicTree(path?: string): Promise<TopicNode[]>
```

The topics below `path` with all levels under them, the whole tree without it.

**`transcribeDictation`** · `src/frontend/lib/client/api/system.ts:103-106` · function · ×1 files · ×2 uses

```ts
export async function transcribeDictation(wav: Blob): Promise<string>
```

Transcribe a 16 kHz mono WAV recording with the backend host's voxtype; empty for silence.

**`updateUserSettings`** · `src/frontend/lib/client/api/system.ts:91-93` · function · ×1 files · ×2 uses

```ts
export async function updateUserSettings(changes: UserSettingsData): Promise<UserSettingsData>
```

Change the named settings, `null` resets one to its default, and answer the stored ones. The request outlives the page.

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
