# `src/frontend/lib/client/api/index.ts`

The HTTP API of the backend, one module per route family: an `export` in a domain file is public, request helpers live…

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
- [`src/frontend/lib/client/api/git.ts`](git.ts.md)
- [`src/frontend/lib/client/api/jupyter.ts`](jupyter.ts.md)
- [`src/frontend/lib/client/api/latex.ts`](latex.ts.md)
- [`src/frontend/lib/client/api/learn.ts`](learn.ts.md)
- [`src/frontend/lib/client/api/memory.ts`](memory.ts.md)
- [`src/frontend/lib/client/api/models.ts`](models.ts.md)
- [`src/frontend/lib/client/api/pi.ts`](pi.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](projects.ts.md)
- [`src/frontend/lib/client/api/shareLinks.ts`](shareLinks.ts.md)
- [`src/frontend/lib/client/api/system.ts`](system.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](threads.ts.md)
- [`src/frontend/lib/client/api/uploads.ts`](uploads.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](workbench.ts.md)
- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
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
| [`ApiError`](../http/request.ts.md#interface-ApiError) | re-export | ×3 | ×3 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/api/index.ts:2` |
| [`ThreadListFilter`](threads.ts.md#interface-ThreadListFilter) | re-export | ×2 | ×7 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchThreadHistory`](threads.ts.md#interface-fetchThreadHistory) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchThreadItems`](threads.ts.md#interface-fetchThreadItems) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchThreads`](threads.ts.md#interface-fetchThreads) | re-export | ×2 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`NewThread`](threads.ts.md#interface-NewThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`archiveThread`](threads.ts.md#interface-archiveThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`deleteThread`](threads.ts.md#interface-deleteThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchBackendConfig`](system.ts.md#interface-fetchBackendConfig) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchBranchMeta`](chat.ts.md#interface-fetchBranchMeta) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`fetchHarnessUsage`](threads.ts.md#interface-fetchHarnessUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchHarnesses`](threads.ts.md#interface-fetchHarnesses) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchImportableSessions`](threads.ts.md#interface-fetchImportableSessions) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchLegacySessionItems`](threads.ts.md#interface-fetchLegacySessionItems) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchModels`](models.ts.md#interface-fetchModels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:3` |
| [`fetchPiCatalog`](models.ts.md#interface-fetchPiCatalog) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:3` |
| [`fetchPrompts`](models.ts.md#interface-fetchPrompts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:3` |
| [`fetchProviderUsage`](system.ts.md#interface-fetchProviderUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/system.ts | `src/frontend/lib/client/api/index.ts:4` |
| [`fetchReasoningLevels`](models.ts.md#interface-fetchReasoningLevels) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/models.ts | `src/frontend/lib/client/api/index.ts:3` |
| [`fetchThread`](threads.ts.md#interface-fetchThread) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchThreadCheckpoints`](threads.ts.md#interface-fetchThreadCheckpoints) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchThreadContextUsage`](threads.ts.md#interface-fetchThreadContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchThreadPending`](threads.ts.md#interface-fetchThreadPending) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchThreadToolStatus`](threads.ts.md#interface-fetchThreadToolStatus) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchThreadUiParts`](threads.ts.md#interface-fetchThreadUiParts) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchThreadUsage`](threads.ts.md#interface-fetchThreadUsage) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`fetchWorktrees`](git.ts.md#interface-fetchWorktrees) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/git.ts | `src/frontend/lib/client/api/index.ts:8` |
| [`fileRootTree`](fileroots.ts.md#interface-fileRootTree) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:7` |
| [`fileRootsEnabled`](fileroots.ts.md#interface-fileRootsEnabled) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/fileroots.ts | `src/frontend/lib/client/api/index.ts:7` |
| [`forkThread`](threads.ts.md#interface-forkThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`importSession`](threads.ts.md#interface-importSession) | re-export | ×1 | ×2 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`listAllDocuments`](documents.ts.md#interface-listAllDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:9` |
| [`listChatHistories`](chat.ts.md#interface-listChatHistories) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/chat.ts | `src/frontend/lib/client/api/index.ts:5` |
| [`listNotes`](documents.ts.md#interface-listNotes) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:9` |
| [`listProjectDocuments`](documents.ts.md#interface-listProjectDocuments) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/documents.ts | `src/frontend/lib/client/api/index.ts:9` |
| [`listProjects`](projects.ts.md#interface-listProjects) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/projects.ts | `src/frontend/lib/client/api/index.ts:13` |
| [`loadTemplateSets`](latex.ts.md#interface-loadTemplateSets) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/latex.ts | `src/frontend/lib/client/api/index.ts:19` |
| [`pinThread`](threads.ts.md#interface-pinThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`postThread`](threads.ts.md#interface-postThread) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`readArchitecture`](architecture.ts.md#interface-readArchitecture) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/architecture.ts | `src/frontend/lib/client/api/index.ts:12` |
| [`readThreadWorkspace`](threadWorkspace.ts.md#interface-readThreadWorkspace) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threadWorkspace.ts | `src/frontend/lib/client/api/index.ts:17` |
| [`searchThreads`](threads.ts.md#interface-searchThreads) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`threadImageUrl`](threads.ts.md#interface-threadImageUrl) | re-export | ×1 | ×1 | from src/frontend/lib/client/api/threads.ts | `src/frontend/lib/client/api/index.ts:16` |
| [`currentConnectionPool`](../http/request.ts.md#interface-currentConnectionPool) | re-export | ×0 | ×0 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/api/index.ts:2` |
| [`leaveConnectionPool`](../http/request.ts.md#interface-leaveConnectionPool) | re-export | ×0 | ×0 | from src/frontend/lib/client/http/request.ts | `src/frontend/lib/client/api/index.ts:2` |

<a id="interface-ApiError"></a>

**`ApiError`** · `src/frontend/lib/client/api/index.ts:2` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md#interface-ApiError)

<a id="interface-ThreadListFilter"></a>

**`ThreadListFilter`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-ThreadListFilter)

<a id="interface-fetchThreadHistory"></a>

**`fetchThreadHistory`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadHistory)

<a id="interface-fetchThreadItems"></a>

**`fetchThreadItems`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadItems)

<a id="interface-fetchThreads"></a>

**`fetchThreads`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreads)

<a id="interface-NewThread"></a>

**`NewThread`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-NewThread)

<a id="interface-archiveThread"></a>

**`archiveThread`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-archiveThread)

<a id="interface-deleteThread"></a>

**`deleteThread`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-deleteThread)

<a id="interface-fetchBackendConfig"></a>

**`fetchBackendConfig`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-fetchBackendConfig)

<a id="interface-fetchBranchMeta"></a>

**`fetchBranchMeta`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](chat.ts.md#interface-fetchBranchMeta)

<a id="interface-fetchHarnessUsage"></a>

**`fetchHarnessUsage`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchHarnessUsage)

<a id="interface-fetchHarnesses"></a>

**`fetchHarnesses`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchHarnesses)

<a id="interface-fetchImportableSessions"></a>

**`fetchImportableSessions`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchImportableSessions)

<a id="interface-fetchLegacySessionItems"></a>

**`fetchLegacySessionItems`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchLegacySessionItems)

<a id="interface-fetchModels"></a>

**`fetchModels`** · `src/frontend/lib/client/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](models.ts.md#interface-fetchModels)

<a id="interface-fetchPiCatalog"></a>

**`fetchPiCatalog`** · `src/frontend/lib/client/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](models.ts.md#interface-fetchPiCatalog)

<a id="interface-fetchPrompts"></a>

**`fetchPrompts`** · `src/frontend/lib/client/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](models.ts.md#interface-fetchPrompts)

<a id="interface-fetchProviderUsage"></a>

**`fetchProviderUsage`** · `src/frontend/lib/client/api/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/system.ts`](system.ts.md#interface-fetchProviderUsage)

<a id="interface-fetchReasoningLevels"></a>

**`fetchReasoningLevels`** · `src/frontend/lib/client/api/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/models.ts`](models.ts.md#interface-fetchReasoningLevels)

<a id="interface-fetchThread"></a>

**`fetchThread`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThread)

<a id="interface-fetchThreadCheckpoints"></a>

**`fetchThreadCheckpoints`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadCheckpoints)

<a id="interface-fetchThreadContextUsage"></a>

**`fetchThreadContextUsage`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadContextUsage)

<a id="interface-fetchThreadPending"></a>

**`fetchThreadPending`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadPending)

<a id="interface-fetchThreadToolStatus"></a>

**`fetchThreadToolStatus`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadToolStatus)

<a id="interface-fetchThreadUiParts"></a>

**`fetchThreadUiParts`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadUiParts)

<a id="interface-fetchThreadUsage"></a>

**`fetchThreadUsage`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-fetchThreadUsage)

<a id="interface-fetchWorktrees"></a>

**`fetchWorktrees`** · `src/frontend/lib/client/api/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/git.ts`](git.ts.md#interface-fetchWorktrees)

<a id="interface-fileRootTree"></a>

**`fileRootTree`** · `src/frontend/lib/client/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](fileroots.ts.md#interface-fileRootTree)

<a id="interface-fileRootsEnabled"></a>

**`fileRootsEnabled`** · `src/frontend/lib/client/api/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/fileroots.ts`](fileroots.ts.md#interface-fileRootsEnabled)

<a id="interface-forkThread"></a>

**`forkThread`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-forkThread)

<a id="interface-importSession"></a>

**`importSession`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-importSession)

<a id="interface-listAllDocuments"></a>

**`listAllDocuments`** · `src/frontend/lib/client/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-listAllDocuments)

<a id="interface-listChatHistories"></a>

**`listChatHistories`** · `src/frontend/lib/client/api/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/chat.ts`](chat.ts.md#interface-listChatHistories)

<a id="interface-listNotes"></a>

**`listNotes`** · `src/frontend/lib/client/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-listNotes)

<a id="interface-listProjectDocuments"></a>

**`listProjectDocuments`** · `src/frontend/lib/client/api/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/documents.ts`](documents.ts.md#interface-listProjectDocuments)

<a id="interface-listProjects"></a>

**`listProjects`** · `src/frontend/lib/client/api/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/projects.ts`](projects.ts.md#interface-listProjects)

<a id="interface-loadTemplateSets"></a>

**`loadTemplateSets`** · `src/frontend/lib/client/api/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/latex.ts`](latex.ts.md#interface-loadTemplateSets)

<a id="interface-pinThread"></a>

**`pinThread`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-pinThread)

<a id="interface-postThread"></a>

**`postThread`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-postThread)

<a id="interface-readArchitecture"></a>

**`readArchitecture`** · `src/frontend/lib/client/api/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/architecture.ts`](architecture.ts.md#interface-readArchitecture)

<a id="interface-readThreadWorkspace"></a>

**`readThreadWorkspace`** · `src/frontend/lib/client/api/index.ts:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threadWorkspace.ts`](threadWorkspace.ts.md#interface-readThreadWorkspace)

<a id="interface-searchThreads"></a>

**`searchThreads`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-searchThreads)

<a id="interface-threadImageUrl"></a>

**`threadImageUrl`** · `src/frontend/lib/client/api/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/client/api/threads.ts`](threads.ts.md#interface-threadImageUrl)

<a id="interface-currentConnectionPool"></a>

**`currentConnectionPool`** · `src/frontend/lib/client/api/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md#interface-currentConnectionPool)

<a id="interface-leaveConnectionPool"></a>

**`leaveConnectionPool`** · `src/frontend/lib/client/api/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md#interface-leaveConnectionPool)
