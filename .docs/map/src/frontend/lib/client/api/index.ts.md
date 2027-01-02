# `src/frontend/lib/client/api/index.ts`

Collects the backend call modules, one per route family, into one import.

Provides:
- The backend calls of the listed modules, plus the error class and the connection-pool switch of the HTTP client

Invariants:
- Any export of a module re-exported whole is public, so request helpers belong in `http/request.ts`
- The requests that delete, rename and move documents stay unlisted: they are public only through `state/documentChanges.ts`, which adds the announcements and list re-reads

Facts:
- `documents.ts` is listed name by name, so a new export there needs a line here
- `references.ts` is left out on purpose: it imports from this file, so listing it would make a cycle; the layer's entry exports it separately
- Features reach a new route-family module once it is listed here

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/api/architecture.ts`](architecture.ts.md)
- [`src/frontend/lib/client/api/canvases.ts`](canvases.ts.md)
- [`src/frontend/lib/client/api/chat.ts`](chat.ts.md)
- [`src/frontend/lib/client/api/decisions.ts`](decisions.ts.md)
- [`src/frontend/lib/client/api/documents.ts`](documents.ts.md)
- [`src/frontend/lib/client/api/factory.ts`](factory.ts.md)
- [`src/frontend/lib/client/api/fileroots.ts`](fileroots.ts.md)
- [`src/frontend/lib/client/api/findings.ts`](findings.ts.md)
- [`src/frontend/lib/client/api/git.ts`](git.ts.md)
- [`src/frontend/lib/client/api/jupyter.ts`](jupyter.ts.md)
- [`src/frontend/lib/client/api/latex.ts`](latex.ts.md)
- [`src/frontend/lib/client/api/library.ts`](library.ts.md)
- [`src/frontend/lib/client/api/logins.ts`](logins.ts.md)
- [`src/frontend/lib/client/api/memory.ts`](memory.ts.md)
- [`src/frontend/lib/client/api/models.ts`](models.ts.md)
- [`src/frontend/lib/client/api/perf.ts`](perf.ts.md)
- [`src/frontend/lib/client/api/pi.ts`](pi.ts.md)
- [`src/frontend/lib/client/api/plugins.ts`](plugins.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](projects.ts.md)
- [`src/frontend/lib/client/api/repoMap.ts`](repoMap.ts.md)
- [`src/frontend/lib/client/api/schedules.ts`](schedules.ts.md)
- [`src/frontend/lib/client/api/shareLinks.ts`](shareLinks.ts.md)
- [`src/frontend/lib/client/api/system.ts`](system.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](threads.ts.md)
- [`src/frontend/lib/client/api/uploads.ts`](uploads.ts.md)
- [`src/frontend/lib/client/api/vaultAccess.ts`](vaultAccess.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](workbench.ts.md)
- [`src/frontend/lib/client/api/zettelkasten.ts`](zettelkasten.ts.md)
- [`src/frontend/lib/client/http/connectionPool.ts`](../http/connectionPool.ts.md)
- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/references.ts`](references.ts.md)
- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/brainstormReader.ts`](../state/brainstormReader.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../state/factoryReads.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](../state/liveThread.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../state/resources.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](../state/sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadLists.ts`](../state/threadLists.ts.md)
- [`src/frontend/lib/client/state/threadUsage.ts`](../state/threadUsage.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](../state/threadWorkspace.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](../state/transcript.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactory`](factory.ts.md#interface-callFactory) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/factory.ts | `src/frontend/lib/client/api/index.ts:31` |
| [`fetchThreadHistory`](threads.ts.md#interface-fetchThreadHistory) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadItems`](threads.ts.md#interface-fetchThreadItems) | re-export | ×2 | ×3 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`ApiCredit`](system.ts.md#interface-ApiCredit) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`ApiError`](../http/request.ts.md#interface-ApiError) | re-export | ×1 | ×3 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/api/index.ts:2` |
| [`ClaudeAccounts`](system.ts.md#interface-ClaudeAccounts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`NewThread`](threads.ts.md#interface-NewThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`ShownFolders`](fileroots.ts.md#interface-ShownFolders) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`ThreadItemsRange`](threads.ts.md#interface-ThreadItemsRange) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`ThreadWorkspaceChanges`](threadWorkspace.ts.md#interface-ThreadWorkspaceChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`archiveThread`](threads.ts.md#interface-archiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`attachRootFile`](fileroots.ts.md#interface-attachRootFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`deleteThread`](threads.ts.md#interface-deleteThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchAgents`](pi.ts.md#interface-fetchAgents) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/pi.ts | `src/frontend/lib/client/api/index.ts:26` |
| [`fetchBackendConfig`](system.ts.md#interface-fetchBackendConfig) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchBranchMeta`](chat.ts.md#interface-fetchBranchMeta) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`fetchChatTools`](chat.ts.md#interface-fetchChatTools) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`fetchClaudeAccounts`](system.ts.md#interface-fetchClaudeAccounts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchClaudeApiKeys`](system.ts.md#interface-fetchClaudeApiKeys) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchHarnesses`](threads.ts.md#interface-fetchHarnesses) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchHosts`](system.ts.md#interface-fetchHosts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchModels`](models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchPiCatalog`](models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchPreviewModels`](system.ts.md#interface-fetchPreviewModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchPrompts`](models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchProviderUsage`](system.ts.md#interface-fetchProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchReasoningLevels`](models.ts.md#interface-fetchReasoningLevels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchThread`](threads.ts.md#interface-fetchThread) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadContextUsage`](threads.ts.md#interface-fetchThreadContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadPending`](threads.ts.md#interface-fetchThreadPending) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadSecrets`](threads.ts.md#interface-fetchThreadSecrets) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadToolStatus`](threads.ts.md#interface-fetchThreadToolStatus) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadUiParts`](threads.ts.md#interface-fetchThreadUiParts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreadUsage`](threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchThreads`](threads.ts.md#interface-fetchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`fetchWorktrees`](git.ts.md#interface-fetchWorktrees) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/api/index.ts:12` |
| [`fileRootTree`](fileroots.ts.md#interface-fileRootTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`fileRootsEnabled`](fileroots.ts.md#interface-fileRootsEnabled) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`listAllDocuments`](documents.ts.md#interface-listAllDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |
| [`listChatHistories`](chat.ts.md#interface-listChatHistories) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`listDecided`](decisions.ts.md#interface-listDecided) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/decisions.ts | `src/frontend/lib/client/api/index.ts:32` |
| [`listNotes`](documents.ts.md#interface-listNotes) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |
| [`listPlugins`](plugins.ts.md#interface-listPlugins) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/plugins.ts | `src/frontend/lib/client/api/index.ts:22` |
| [`listProjectDocuments`](documents.ts.md#interface-listProjectDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |
| [`listProjects`](projects.ts.md#interface-listProjects) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/api/index.ts:21` |
| [`loadFileViewerText`](fileroots.ts.md#interface-loadFileViewerText) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`loadTemplateSets`](latex.ts.md#interface-loadTemplateSets) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/api/index.ts:30` |
| [`markThreadReadNow`](threads.ts.md#interface-markThreadReadNow) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`pinThread`](threads.ts.md#interface-pinThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`postThread`](threads.ts.md#interface-postThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`readArchitecture`](architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/api/index.ts:20` |
| [`readSubagentReport`](threadWorkspace.ts.md#interface-readSubagentReport) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readSubagentThreads`](threadWorkspace.ts.md#interface-readSubagentThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readThreadSubagents`](threadWorkspace.ts.md#interface-readThreadSubagents) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readThreadWorkspace`](threadWorkspace.ts.md#interface-readThreadWorkspace) | re-export | ×1 | ×3 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readThreadWorkspaceChanges`](threadWorkspace.ts.md#interface-readThreadWorkspaceChanges) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`readUnmergedThreads`](threadWorkspace.ts.md#interface-readUnmergedThreads) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:28` |
| [`renameThread`](threads.ts.md#interface-renameThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`searchThreads`](threads.ts.md#interface-searchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`threadImageUrl`](threads.ts.md#interface-threadImageUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`threadThumbnailUrl`](threads.ts.md#interface-threadThumbnailUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:27` |
| [`writeArchitectureSource`](architecture.ts.md#interface-writeArchitectureSource) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/api/index.ts:20` |
| [`writeDocument`](documents.ts.md#interface-writeDocument) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`writeRootFile`](fileroots.ts.md#interface-writeRootFile) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:10` |
| [`RenamedDocument`](documents.ts.md#interface-RenamedDocument) | re-export | ×0 | ×0 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`addDocument`](documents.ts.md#interface-addDocument) | re-export | ×0 | ×0 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |
| [`addRootFilesToProject`](documents.ts.md#interface-addRootFilesToProject) | re-export | ×0 | ×0 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |
| [`createDocument`](documents.ts.md#interface-createDocument) | re-export | ×0 | ×0 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |
| [`currentConnectionPool`](../http/connectionPool.ts.md#interface-currentConnectionPool) | re-export | ×0 | ×0 | from src/frontend/lib/client/http/connectionPool.ts | `src/frontend/lib/client/api/index.ts:3` |
| [`leaveConnectionPool`](../http/connectionPool.ts.md#interface-leaveConnectionPool) | re-export | ×0 | ×0 | from src/frontend/lib/client/http/connectionPool.ts | `src/frontend/lib/client/api/index.ts:3` |
| [`writeBinaryDocument`](documents.ts.md#interface-writeBinaryDocument) | re-export | ×0 | ×0 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:15` |

<a id="interface-callFactory"></a>

**`callFactory`** · `src/frontend/lib/client/api/index.ts:31` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/factory.ts`](factory.ts.md#interface-callFactory)

<a id="interface-fetchThreadHistory"></a>

**`fetchThreadHistory`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadHistory)

<a id="interface-fetchThreadItems"></a>

**`fetchThreadItems`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadItems)

<a id="interface-ApiCredit"></a>

**`ApiCredit`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-ApiCredit)

<a id="interface-ApiError"></a>

**`ApiError`** · `src/frontend/lib/client/api/index.ts:2` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md#interface-ApiError)

<a id="interface-ClaudeAccounts"></a>

**`ClaudeAccounts`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-ClaudeAccounts)

<a id="interface-NewThread"></a>

**`NewThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-NewThread)

<a id="interface-ShownFolders"></a>

**`ShownFolders`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](fileroots.ts.md#interface-ShownFolders)

<a id="interface-ThreadItemsRange"></a>

**`ThreadItemsRange`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-ThreadItemsRange)

<a id="interface-ThreadWorkspaceChanges"></a>

**`ThreadWorkspaceChanges`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md#interface-ThreadWorkspaceChanges)

<a id="interface-archiveThread"></a>

**`archiveThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-archiveThread)

<a id="interface-attachRootFile"></a>

**`attachRootFile`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](fileroots.ts.md#interface-attachRootFile)

<a id="interface-deleteThread"></a>

**`deleteThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-deleteThread)

<a id="interface-fetchAgents"></a>

**`fetchAgents`** · `src/frontend/lib/client/api/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/pi.ts`](pi.ts.md#interface-fetchAgents)

<a id="interface-fetchBackendConfig"></a>

**`fetchBackendConfig`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-fetchBackendConfig)

<a id="interface-fetchBranchMeta"></a>

**`fetchBranchMeta`** · `src/frontend/lib/client/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](chat.ts.md#interface-fetchBranchMeta)

<a id="interface-fetchChatTools"></a>

**`fetchChatTools`** · `src/frontend/lib/client/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](chat.ts.md#interface-fetchChatTools)

<a id="interface-fetchClaudeAccounts"></a>

**`fetchClaudeAccounts`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-fetchClaudeAccounts)

<a id="interface-fetchClaudeApiKeys"></a>

**`fetchClaudeApiKeys`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-fetchClaudeApiKeys)

<a id="interface-fetchHarnesses"></a>

**`fetchHarnesses`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchHarnesses)

<a id="interface-fetchHosts"></a>

**`fetchHosts`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-fetchHosts)

<a id="interface-fetchModels"></a>

**`fetchModels`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](models.ts.md#interface-fetchModels)

<a id="interface-fetchPiCatalog"></a>

**`fetchPiCatalog`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](models.ts.md#interface-fetchPiCatalog)

<a id="interface-fetchPreviewModels"></a>

**`fetchPreviewModels`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-fetchPreviewModels)

<a id="interface-fetchPrompts"></a>

**`fetchPrompts`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](models.ts.md#interface-fetchPrompts)

<a id="interface-fetchProviderUsage"></a>

**`fetchProviderUsage`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-fetchProviderUsage)

<a id="interface-fetchReasoningLevels"></a>

**`fetchReasoningLevels`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](models.ts.md#interface-fetchReasoningLevels)

<a id="interface-fetchThread"></a>

**`fetchThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThread)

<a id="interface-fetchThreadContextUsage"></a>

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadContextUsage)

<a id="interface-fetchThreadPending"></a>

**`fetchThreadPending`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadPending)

<a id="interface-fetchThreadSecrets"></a>

**`fetchThreadSecrets`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadSecrets)

<a id="interface-fetchThreadToolStatus"></a>

**`fetchThreadToolStatus`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadToolStatus)

<a id="interface-fetchThreadUiParts"></a>

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadUiParts)

<a id="interface-fetchThreadUsage"></a>

**`fetchThreadUsage`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadUsage)

<a id="interface-fetchThreads"></a>

**`fetchThreads`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreads)

<a id="interface-fetchWorktrees"></a>

**`fetchWorktrees`** · `src/frontend/lib/client/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](git.ts.md#interface-fetchWorktrees)

<a id="interface-fileRootTree"></a>

**`fileRootTree`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](fileroots.ts.md#interface-fileRootTree)

<a id="interface-fileRootsEnabled"></a>

**`fileRootsEnabled`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](fileroots.ts.md#interface-fileRootsEnabled)

<a id="interface-listAllDocuments"></a>

**`listAllDocuments`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-listAllDocuments)

<a id="interface-listChatHistories"></a>

**`listChatHistories`** · `src/frontend/lib/client/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](chat.ts.md#interface-listChatHistories)

<a id="interface-listDecided"></a>

**`listDecided`** · `src/frontend/lib/client/api/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/decisions.ts`](decisions.ts.md#interface-listDecided)

<a id="interface-listNotes"></a>

**`listNotes`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-listNotes)

<a id="interface-listPlugins"></a>

**`listPlugins`** · `src/frontend/lib/client/api/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/plugins.ts`](plugins.ts.md#interface-listPlugins)

<a id="interface-listProjectDocuments"></a>

**`listProjectDocuments`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-listProjectDocuments)

<a id="interface-listProjects"></a>

**`listProjects`** · `src/frontend/lib/client/api/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](projects.ts.md#interface-listProjects)

<a id="interface-loadFileViewerText"></a>

**`loadFileViewerText`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](fileroots.ts.md#interface-loadFileViewerText)

<a id="interface-loadTemplateSets"></a>

**`loadTemplateSets`** · `src/frontend/lib/client/api/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](latex.ts.md#interface-loadTemplateSets)

<a id="interface-markThreadReadNow"></a>

**`markThreadReadNow`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-markThreadReadNow)

<a id="interface-pinThread"></a>

**`pinThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-pinThread)

<a id="interface-postThread"></a>

**`postThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-postThread)

<a id="interface-readArchitecture"></a>

**`readArchitecture`** · `src/frontend/lib/client/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](architecture.ts.md#interface-readArchitecture)

<a id="interface-readSubagentReport"></a>

**`readSubagentReport`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md#interface-readSubagentReport)

<a id="interface-readSubagentThreads"></a>

**`readSubagentThreads`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md#interface-readSubagentThreads)

<a id="interface-readThreadSubagents"></a>

**`readThreadSubagents`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md#interface-readThreadSubagents)

<a id="interface-readThreadWorkspace"></a>

**`readThreadWorkspace`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md#interface-readThreadWorkspace)

<a id="interface-readThreadWorkspaceChanges"></a>

**`readThreadWorkspaceChanges`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md#interface-readThreadWorkspaceChanges)

<a id="interface-readUnmergedThreads"></a>

**`readUnmergedThreads`** · `src/frontend/lib/client/api/index.ts:28` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md#interface-readUnmergedThreads)

<a id="interface-renameThread"></a>

**`renameThread`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-renameThread)

<a id="interface-searchThreads"></a>

**`searchThreads`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-searchThreads)

<a id="interface-threadImageUrl"></a>

**`threadImageUrl`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-threadImageUrl)

<a id="interface-threadThumbnailUrl"></a>

**`threadThumbnailUrl`** · `src/frontend/lib/client/api/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-threadThumbnailUrl)

<a id="interface-writeArchitectureSource"></a>

**`writeArchitectureSource`** · `src/frontend/lib/client/api/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](architecture.ts.md#interface-writeArchitectureSource)

<a id="interface-writeDocument"></a>

**`writeDocument`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-writeDocument)

<a id="interface-writeRootFile"></a>

**`writeRootFile`** · `src/frontend/lib/client/api/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](fileroots.ts.md#interface-writeRootFile)

<a id="interface-RenamedDocument"></a>

**`RenamedDocument`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-RenamedDocument)

<a id="interface-addDocument"></a>

**`addDocument`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-addDocument)

<a id="interface-addRootFilesToProject"></a>

**`addRootFilesToProject`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-addRootFilesToProject)

<a id="interface-createDocument"></a>

**`createDocument`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-createDocument)

<a id="interface-currentConnectionPool"></a>

**`currentConnectionPool`** · `src/frontend/lib/client/api/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/client/http/connectionPool.ts`](../http/connectionPool.ts.md#interface-currentConnectionPool)

<a id="interface-leaveConnectionPool"></a>

**`leaveConnectionPool`** · `src/frontend/lib/client/api/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/client/http/connectionPool.ts`](../http/connectionPool.ts.md#interface-leaveConnectionPool)

<a id="interface-writeBinaryDocument"></a>

**`writeBinaryDocument`** · `src/frontend/lib/client/api/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-writeBinaryDocument)
