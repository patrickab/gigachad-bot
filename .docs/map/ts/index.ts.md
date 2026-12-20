# `ts/index.ts`

The package entry of repo-map: re-exports its public read, write, render and query functions and types.

The library's single public surface, mapped from package.json `exports`. It exports nothing of the viewer and never loads it.

Consumes:
- ts/pages, ts/notes, ts/views, ts/render, ts/module-map, ts/affected-tests.ts, ts/store.ts, ts/git.ts, ts/types.ts

Provides:
- readPage, writeOverview, renderPage, readModuleMap
- readNote, noteStates, readNoteVersions, writeNote, confirmNotes, renderNote, readRepository
- readRepositoryIndex, readMapViews and their renderers, renderMap, isRenderedPath, affectedTests
- listRepositories, resolveStore, repoStoreName, headCommit, RepoMapError and the public types
- Writer and reader guidance texts

Invariants:
- The viewer (ts/visualize) and the CLI modules are not exported

## Directory

- [`ts/`](../ts.md)

## Imports

- [`ts/affected-tests.ts`](affected-tests.ts.md)
- [`ts/git.ts`](git.ts.md)
- [`ts/module-map/index.ts`](module-map/index.ts.md)
- [`ts/module-map/tree.ts`](module-map/tree.ts.md)
- [`ts/notes/guidance.ts`](notes/guidance.ts.md)
- [`ts/notes/read.ts`](notes/read.ts.md)
- [`ts/notes/render.ts`](notes/render.ts.md)
- [`ts/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`ts/notes/types.ts`](notes/types.ts.md)
- [`ts/notes/write.ts`](notes/write.ts.md)
- [`ts/pages/page.ts`](pages/page.ts.md)
- [`ts/pages/render.ts`](pages/render.ts.md)
- [`ts/render/render.ts`](render/render.ts.md)
- [`ts/store.ts`](store.ts.md)
- [`ts/types.ts`](types.ts.md)
- [`ts/views/render.ts`](views/render.ts.md)
- [`ts/views/types.ts`](views/types.ts.md)
- [`ts/views/views.ts`](views/views.ts.md)

## Imported by

- [`ts/cli/repository.ts`](cli/repository.ts.md)
- [`ts/visualize/client-lib.ts`](visualize/client-lib.ts.md)
- [`ts/visualize/client.ts`](visualize/client.ts.md)
- [`ts/visualize/client/app.ts`](visualize/client/app.ts.md)
- [`ts/visualize/client/canvas-lib.ts`](visualize/client/canvas-lib.ts.md)
- [`ts/visualize/client/canvas.ts`](visualize/client/canvas.ts.md)
- [`ts/visualize/client/data.ts`](visualize/client/data.ts.md)
- [`ts/visualize/client/palette-lib.ts`](visualize/client/palette-lib.ts.md)
- [`ts/visualize/client/sidebar.ts`](visualize/client/sidebar.ts.md)
- [`ts/visualize/client/test-fixtures.ts`](visualize/client/test-fixtures.ts.md)
- [`ts/visualize/client/wiki-lib.ts`](visualize/client/wiki-lib.ts.md)
- [`ts/visualize/export.ts`](visualize/export.ts.md)
- [`ts/visualize/graph.ts`](visualize/graph.ts.md)
- [`ts/visualize/server.ts`](visualize/server.ts.md)
- [`ts/visualize/types.ts`](visualize/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KnownRepository`](store.ts.md#interface-KnownRepository) | re-export | ×8 | ×20 | from ts/store.ts | `ts/index.ts:34` |
| [`FileState`](notes/types.ts.md#interface-FileState) | re-export | ×6 | ×17 | from ts/notes/types.ts | `ts/index.ts:41` |
| [`listRepositories`](store.ts.md#interface-listRepositories) | re-export | ×4 | ×5 | from ts/store.ts | `ts/index.ts:34` |
| [`FileView`](notes/types.ts.md#interface-FileView) | re-export | ×3 | ×3 | from ts/notes/types.ts | `ts/index.ts:43` |
| [`DirectoryView`](notes/types.ts.md#interface-DirectoryView) | re-export | ×2 | ×2 | from ts/notes/types.ts | `ts/index.ts:37` |
| [`Overview`](types.ts.md#interface-Overview) | re-export | ×2 | ×3 | from ts/types.ts | `ts/index.ts:60` |
| [`resolveStore`](store.ts.md#interface-resolveStore) | re-export | ×2 | ×2 | from ts/store.ts | `ts/index.ts:34` |
| [`ContentHash`](notes/types.ts.md#interface-ContentHash) | re-export | ×1 | ×1 | from ts/notes/types.ts | `ts/index.ts:36` |
| [`DirectoryFull`](views/types.ts.md#interface-DirectoryFull) | re-export | ×1 | ×3 | from ts/views/types.ts | `ts/index.ts:19` |
| [`DirectoryMapView`](views/types.ts.md#interface-DirectoryMapView) | re-export | ×1 | ×1 | from ts/views/types.ts | `ts/index.ts:20` |
| [`FileInterface`](notes/types.ts.md#interface-FileInterface) | re-export | ×1 | ×5 | from ts/notes/types.ts | `ts/index.ts:39` |
| [`FileMapView`](views/types.ts.md#interface-FileMapView) | re-export | ×1 | ×1 | from ts/views/types.ts | `ts/index.ts:22` |
| [`FileNote`](notes/types.ts.md#interface-FileNote) | re-export | ×1 | ×1 | from ts/notes/types.ts | `ts/index.ts:40` |
| [`FileStatus`](notes/types.ts.md#interface-FileStatus) | re-export | ×1 | ×1 | from ts/notes/types.ts | `ts/index.ts:42` |
| [`MapViewEntry`](views/types.ts.md#interface-MapViewEntry) | re-export | ×1 | ×2 | from ts/views/types.ts | `ts/index.ts:26` |
| [`MapViewRequest`](views/types.ts.md#interface-MapViewRequest) | re-export | ×1 | ×1 | from ts/views/types.ts | `ts/index.ts:27` |
| [`NoteRead`](notes/types.ts.md#interface-NoteRead) | re-export | ×1 | ×1 | from ts/notes/types.ts | `ts/index.ts:45` |
| [`RepositorySnapshot`](notes/types.ts.md#interface-RepositorySnapshot) | re-export | ×1 | ×7 | from ts/notes/types.ts | `ts/index.ts:51` |
| [`StaleReason`](types.ts.md#interface-StaleReason) | re-export | ×1 | ×1 | from ts/types.ts | `ts/index.ts:68` |
| [`StoreOptions`](types.ts.md#interface-StoreOptions) | re-export | ×1 | ×2 | from ts/types.ts | `ts/index.ts:69` |
| [`readMapViews`](views/views.ts.md#interface-readMapViews) | re-export | ×1 | ×1 | from ts/views/views.ts | `ts/index.ts:16` |
| [`readRepository`](notes/snapshot.ts.md#interface-readRepository) | re-export | ×1 | ×4 | from ts/notes/snapshot.ts | `ts/index.ts:8` |
| [`repoStoreName`](git.ts.md#interface-repoStoreName) | re-export | ×1 | ×1 | from ts/git.ts | `ts/index.ts:54` |
| [`AffectedTests`](affected-tests.ts.md#interface-AffectedTests) | re-export | ×0 | ×0 | from ts/affected-tests.ts | `ts/index.ts:33` |
| [`AffectedTestsRequest`](affected-tests.ts.md#interface-AffectedTestsRequest) | re-export | ×0 | ×0 | from ts/affected-tests.ts | `ts/index.ts:33` |
| [`Author`](types.ts.md#interface-Author) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:57` |
| [`ChangeRow`](types.ts.md#interface-ChangeRow) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:58` |
| [`DirectoryPath`](types.ts.md#interface-DirectoryPath) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:59` |
| [`DirectoryState`](views/types.ts.md#interface-DirectoryState) | re-export | ×0 | ×0 | from ts/views/types.ts | `ts/index.ts:21` |
| [`FileEntry`](notes/types.ts.md#interface-FileEntry) | re-export | ×0 | ×0 | from ts/notes/types.ts | `ts/index.ts:38` |
| [`IndexDirectory`](views/types.ts.md#interface-IndexDirectory) | re-export | ×0 | ×0 | from ts/views/types.ts | `ts/index.ts:23` |
| [`IndexFile`](views/types.ts.md#interface-IndexFile) | re-export | ×0 | ×0 | from ts/views/types.ts | `ts/index.ts:24` |
| [`InterfaceKind`](notes/types.ts.md#interface-InterfaceKind) | re-export | ×0 | ×0 | from ts/notes/types.ts | `ts/index.ts:44` |
| [`MapDetail`](views/types.ts.md#interface-MapDetail) | re-export | ×0 | ×0 | from ts/views/types.ts | `ts/index.ts:25` |
| [`NOTE_READER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_READER_GUIDANCE) | re-export | ×0 | ×0 | from ts/notes/guidance.ts | `ts/index.ts:12` |
| [`NOTE_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_WRITER_GUIDANCE) | re-export | ×0 | ×0 | from ts/notes/guidance.ts | `ts/index.ts:10` |
| [`NoteText`](notes/types.ts.md#interface-NoteText) | re-export | ×0 | ×0 | from ts/notes/types.ts | `ts/index.ts:46` |
| [`NoteVersion`](notes/types.ts.md#interface-NoteVersion) | re-export | ×0 | ×0 | from ts/notes/types.ts | `ts/index.ts:47` |
| [`NoteWrite`](notes/types.ts.md#interface-NoteWrite) | re-export | ×0 | ×0 | from ts/notes/types.ts | `ts/index.ts:48` |
| [`NotesConfirm`](notes/types.ts.md#interface-NotesConfirm) | re-export | ×0 | ×0 | from ts/notes/types.ts | `ts/index.ts:49` |
| [`NotesReadOptions`](notes/types.ts.md#interface-NotesReadOptions) | re-export | ×0 | ×0 | from ts/notes/types.ts | `ts/index.ts:50` |
| [`OVERVIEW_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-OVERVIEW_WRITER_GUIDANCE) | re-export | ×0 | ×0 | from ts/notes/guidance.ts | `ts/index.ts:11` |
| [`OverviewParts`](types.ts.md#interface-OverviewParts) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:61` |
| [`OverviewPartsWrite`](types.ts.md#interface-OverviewPartsWrite) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:62` |
| [`OverviewVersion`](types.ts.md#interface-OverviewVersion) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:63` |
| [`OverviewWrite`](types.ts.md#interface-OverviewWrite) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:64` |
| [`Page`](types.ts.md#interface-Page) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:65` |
| [`PageChild`](types.ts.md#interface-PageChild) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:66` |
| [`PageFile`](types.ts.md#interface-PageFile) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:67` |
| [`RenderOptions`](render/render.ts.md#interface-RenderOptions) | re-export | ×0 | ×0 | from ts/render/render.ts | `ts/index.ts:31` |
| [`RenderResult`](render/render.ts.md#interface-RenderResult) | re-export | ×0 | ×0 | from ts/render/render.ts | `ts/index.ts:31` |
| [`RepoMapError`](types.ts.md#interface-RepoMapError) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:56` |
| [`RepositoryIndex`](views/types.ts.md#interface-RepositoryIndex) | re-export | ×0 | ×0 | from ts/views/types.ts | `ts/index.ts:28` |
| [`ResolvedStore`](store.ts.md#interface-ResolvedStore) | re-export | ×0 | ×0 | from ts/store.ts | `ts/index.ts:34` |
| [`SnapshotDiagnostics`](notes/types.ts.md#interface-SnapshotDiagnostics) | re-export | ×0 | ×0 | from ts/notes/types.ts | `ts/index.ts:52` |
| [`UnknownMapPath`](views/types.ts.md#interface-UnknownMapPath) | re-export | ×0 | ×0 | from ts/views/types.ts | `ts/index.ts:29` |
| [`WriteResult`](types.ts.md#interface-WriteResult) | re-export | ×0 | ×0 | from ts/types.ts | `ts/index.ts:70` |
| [`affectedTests`](affected-tests.ts.md#interface-affectedTests) | re-export | ×0 | ×0 | from ts/affected-tests.ts | `ts/index.ts:33` |
| [`confirmNotes`](notes/write.ts.md#interface-confirmNotes) | re-export | ×0 | ×0 | from ts/notes/write.ts | `ts/index.ts:6` |
| [`headCommit`](git.ts.md#interface-headCommit) | re-export | ×0 | ×0 | from ts/git.ts | `ts/index.ts:54` |
| [`isRenderedPath`](module-map/tree.ts.md#interface-isRenderedPath) | re-export | ×0 | ×0 | from ts/module-map/tree.ts | `ts/index.ts:32` |
| [`noteStates`](notes/read.ts.md#interface-noteStates) | re-export | ×0 | ×0 | from ts/notes/read.ts | `ts/index.ts:5` |
| [`readModuleMap`](module-map/index.ts.md#interface-readModuleMap) | re-export | ×0 | ×0 | from ts/module-map/index.ts | `ts/index.ts:4` |
| [`readNote`](notes/read.ts.md#interface-readNote) | re-export | ×0 | ×0 | from ts/notes/read.ts | `ts/index.ts:5` |
| [`readNoteVersions`](notes/read.ts.md#interface-readNoteVersions) | re-export | ×0 | ×0 | from ts/notes/read.ts | `ts/index.ts:5` |
| [`readPage`](pages/page.ts.md#interface-readPage) | re-export | ×0 | ×0 | from ts/pages/page.ts | `ts/index.ts:2` |
| [`readRepositoryIndex`](views/views.ts.md#interface-readRepositoryIndex) | re-export | ×0 | ×0 | from ts/views/views.ts | `ts/index.ts:16` |
| [`readWriterGuidance`](notes/guidance.ts.md#interface-readWriterGuidance) | re-export | ×0 | ×0 | from ts/notes/guidance.ts | `ts/index.ts:14` |
| [`readWriterInstructions`](notes/guidance.ts.md#interface-readWriterInstructions) | re-export | ×0 | ×0 | from ts/notes/guidance.ts | `ts/index.ts:13` |
| [`renderMap`](render/render.ts.md#interface-renderMap) | re-export | ×0 | ×0 | from ts/render/render.ts | `ts/index.ts:31` |
| [`renderMapViews`](views/render.ts.md#interface-renderMapViews) | re-export | ×0 | ×0 | from ts/views/render.ts | `ts/index.ts:17` |
| [`renderNote`](notes/render.ts.md#interface-renderNote) | re-export | ×0 | ×0 | from ts/notes/render.ts | `ts/index.ts:7` |
| [`renderPage`](pages/render.ts.md#interface-renderPage) | re-export | ×0 | ×0 | from ts/pages/render.ts | `ts/index.ts:3` |
| [`renderRepositoryIndex`](views/render.ts.md#interface-renderRepositoryIndex) | re-export | ×0 | ×0 | from ts/views/render.ts | `ts/index.ts:17` |
| [`writeNote`](notes/write.ts.md#interface-writeNote) | re-export | ×0 | ×0 | from ts/notes/write.ts | `ts/index.ts:6` |
| [`writeOverview`](pages/page.ts.md#interface-writeOverview) | re-export | ×0 | ×0 | from ts/pages/page.ts | `ts/index.ts:2` |

<a id="interface-KnownRepository"></a>

**`KnownRepository`** · `ts/index.ts:34` · re-export · ×8 files · ×20 uses

Defined in [`ts/store.ts`](store.ts.md#interface-KnownRepository)

<a id="interface-FileState"></a>

**`FileState`** · `ts/index.ts:41` · re-export · ×6 files · ×17 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-FileState)

<a id="interface-listRepositories"></a>

**`listRepositories`** · `ts/index.ts:34` · re-export · ×4 files · ×5 uses

Defined in [`ts/store.ts`](store.ts.md#interface-listRepositories)

<a id="interface-FileView"></a>

**`FileView`** · `ts/index.ts:43` · re-export · ×3 files · ×3 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-FileView)

<a id="interface-DirectoryView"></a>

**`DirectoryView`** · `ts/index.ts:37` · re-export · ×2 files · ×2 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-DirectoryView)

<a id="interface-Overview"></a>

**`Overview`** · `ts/index.ts:60` · re-export · ×2 files · ×3 uses

Defined in [`ts/types.ts`](types.ts.md#interface-Overview)

<a id="interface-resolveStore"></a>

**`resolveStore`** · `ts/index.ts:34` · re-export · ×2 files · ×2 uses

Defined in [`ts/store.ts`](store.ts.md#interface-resolveStore)

<a id="interface-ContentHash"></a>

**`ContentHash`** · `ts/index.ts:36` · re-export · ×1 files · ×1 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-ContentHash)

<a id="interface-DirectoryFull"></a>

**`DirectoryFull`** · `ts/index.ts:19` · re-export · ×1 files · ×3 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-DirectoryFull)

<a id="interface-DirectoryMapView"></a>

**`DirectoryMapView`** · `ts/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-DirectoryMapView)

<a id="interface-FileInterface"></a>

**`FileInterface`** · `ts/index.ts:39` · re-export · ×1 files · ×5 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-FileInterface)

<a id="interface-FileMapView"></a>

**`FileMapView`** · `ts/index.ts:22` · re-export · ×1 files · ×1 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-FileMapView)

<a id="interface-FileNote"></a>

**`FileNote`** · `ts/index.ts:40` · re-export · ×1 files · ×1 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-FileNote)

<a id="interface-FileStatus"></a>

**`FileStatus`** · `ts/index.ts:42` · re-export · ×1 files · ×1 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-FileStatus)

<a id="interface-MapViewEntry"></a>

**`MapViewEntry`** · `ts/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-MapViewEntry)

<a id="interface-MapViewRequest"></a>

**`MapViewRequest`** · `ts/index.ts:27` · re-export · ×1 files · ×1 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-MapViewRequest)

<a id="interface-NoteRead"></a>

**`NoteRead`** · `ts/index.ts:45` · re-export · ×1 files · ×1 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-NoteRead)

<a id="interface-RepositorySnapshot"></a>

**`RepositorySnapshot`** · `ts/index.ts:51` · re-export · ×1 files · ×7 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-RepositorySnapshot)

<a id="interface-StaleReason"></a>

**`StaleReason`** · `ts/index.ts:68` · re-export · ×1 files · ×1 uses

Defined in [`ts/types.ts`](types.ts.md#interface-StaleReason)

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `ts/index.ts:69` · re-export · ×1 files · ×2 uses

Defined in [`ts/types.ts`](types.ts.md#interface-StoreOptions)

<a id="interface-readMapViews"></a>

**`readMapViews`** · `ts/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`ts/views/views.ts`](views/views.ts.md#interface-readMapViews)

<a id="interface-readRepository"></a>

**`readRepository`** · `ts/index.ts:8` · re-export · ×1 files · ×4 uses

Defined in [`ts/notes/snapshot.ts`](notes/snapshot.ts.md#interface-readRepository)

<a id="interface-repoStoreName"></a>

**`repoStoreName`** · `ts/index.ts:54` · re-export · ×1 files · ×1 uses

Defined in [`ts/git.ts`](git.ts.md#interface-repoStoreName)

<a id="interface-AffectedTests"></a>

**`AffectedTests`** · `ts/index.ts:33` · re-export · ×0 files · ×0 uses

Defined in [`ts/affected-tests.ts`](affected-tests.ts.md#interface-AffectedTests)

<a id="interface-AffectedTestsRequest"></a>

**`AffectedTestsRequest`** · `ts/index.ts:33` · re-export · ×0 files · ×0 uses

Defined in [`ts/affected-tests.ts`](affected-tests.ts.md#interface-AffectedTestsRequest)

<a id="interface-Author"></a>

**`Author`** · `ts/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-Author)

<a id="interface-ChangeRow"></a>

**`ChangeRow`** · `ts/index.ts:58` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-ChangeRow)

<a id="interface-DirectoryPath"></a>

**`DirectoryPath`** · `ts/index.ts:59` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-DirectoryPath)

<a id="interface-DirectoryState"></a>

**`DirectoryState`** · `ts/index.ts:21` · re-export · ×0 files · ×0 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-DirectoryState)

<a id="interface-FileEntry"></a>

**`FileEntry`** · `ts/index.ts:38` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-FileEntry)

<a id="interface-IndexDirectory"></a>

**`IndexDirectory`** · `ts/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-IndexDirectory)

<a id="interface-IndexFile"></a>

**`IndexFile`** · `ts/index.ts:24` · re-export · ×0 files · ×0 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-IndexFile)

<a id="interface-InterfaceKind"></a>

**`InterfaceKind`** · `ts/index.ts:44` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-InterfaceKind)

<a id="interface-MapDetail"></a>

**`MapDetail`** · `ts/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-MapDetail)

<a id="interface-NOTE_READER_GUIDANCE"></a>

**`NOTE_READER_GUIDANCE`** · `ts/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/guidance.ts`](notes/guidance.ts.md#interface-NOTE_READER_GUIDANCE)

<a id="interface-NOTE_WRITER_GUIDANCE"></a>

**`NOTE_WRITER_GUIDANCE`** · `ts/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/guidance.ts`](notes/guidance.ts.md#interface-NOTE_WRITER_GUIDANCE)

<a id="interface-NoteText"></a>

**`NoteText`** · `ts/index.ts:46` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-NoteText)

<a id="interface-NoteVersion"></a>

**`NoteVersion`** · `ts/index.ts:47` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-NoteVersion)

<a id="interface-NoteWrite"></a>

**`NoteWrite`** · `ts/index.ts:48` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-NoteWrite)

<a id="interface-NotesConfirm"></a>

**`NotesConfirm`** · `ts/index.ts:49` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-NotesConfirm)

<a id="interface-NotesReadOptions"></a>

**`NotesReadOptions`** · `ts/index.ts:50` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-NotesReadOptions)

<a id="interface-OVERVIEW_WRITER_GUIDANCE"></a>

**`OVERVIEW_WRITER_GUIDANCE`** · `ts/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/guidance.ts`](notes/guidance.ts.md#interface-OVERVIEW_WRITER_GUIDANCE)

<a id="interface-OverviewParts"></a>

**`OverviewParts`** · `ts/index.ts:61` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-OverviewParts)

<a id="interface-OverviewPartsWrite"></a>

**`OverviewPartsWrite`** · `ts/index.ts:62` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-OverviewPartsWrite)

<a id="interface-OverviewVersion"></a>

**`OverviewVersion`** · `ts/index.ts:63` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-OverviewVersion)

<a id="interface-OverviewWrite"></a>

**`OverviewWrite`** · `ts/index.ts:64` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-OverviewWrite)

<a id="interface-Page"></a>

**`Page`** · `ts/index.ts:65` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-Page)

<a id="interface-PageChild"></a>

**`PageChild`** · `ts/index.ts:66` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-PageChild)

<a id="interface-PageFile"></a>

**`PageFile`** · `ts/index.ts:67` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-PageFile)

<a id="interface-RenderOptions"></a>

**`RenderOptions`** · `ts/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`ts/render/render.ts`](render/render.ts.md#interface-RenderOptions)

<a id="interface-RenderResult"></a>

**`RenderResult`** · `ts/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`ts/render/render.ts`](render/render.ts.md#interface-RenderResult)

<a id="interface-RepoMapError"></a>

**`RepoMapError`** · `ts/index.ts:56` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-RepoMapError)

<a id="interface-RepositoryIndex"></a>

**`RepositoryIndex`** · `ts/index.ts:28` · re-export · ×0 files · ×0 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-RepositoryIndex)

<a id="interface-ResolvedStore"></a>

**`ResolvedStore`** · `ts/index.ts:34` · re-export · ×0 files · ×0 uses

Defined in [`ts/store.ts`](store.ts.md#interface-ResolvedStore)

<a id="interface-SnapshotDiagnostics"></a>

**`SnapshotDiagnostics`** · `ts/index.ts:52` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/types.ts`](notes/types.ts.md#interface-SnapshotDiagnostics)

<a id="interface-UnknownMapPath"></a>

**`UnknownMapPath`** · `ts/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`ts/views/types.ts`](views/types.ts.md#interface-UnknownMapPath)

<a id="interface-WriteResult"></a>

**`WriteResult`** · `ts/index.ts:70` · re-export · ×0 files · ×0 uses

Defined in [`ts/types.ts`](types.ts.md#interface-WriteResult)

<a id="interface-affectedTests"></a>

**`affectedTests`** · `ts/index.ts:33` · re-export · ×0 files · ×0 uses

Defined in [`ts/affected-tests.ts`](affected-tests.ts.md#interface-affectedTests)

<a id="interface-confirmNotes"></a>

**`confirmNotes`** · `ts/index.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/write.ts`](notes/write.ts.md#interface-confirmNotes)

<a id="interface-headCommit"></a>

**`headCommit`** · `ts/index.ts:54` · re-export · ×0 files · ×0 uses

Defined in [`ts/git.ts`](git.ts.md#interface-headCommit)

<a id="interface-isRenderedPath"></a>

**`isRenderedPath`** · `ts/index.ts:32` · re-export · ×0 files · ×0 uses

Defined in [`ts/module-map/tree.ts`](module-map/tree.ts.md#interface-isRenderedPath)

<a id="interface-noteStates"></a>

**`noteStates`** · `ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/read.ts`](notes/read.ts.md#interface-noteStates)

<a id="interface-readModuleMap"></a>

**`readModuleMap`** · `ts/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`ts/module-map/index.ts`](module-map/index.ts.md#interface-readModuleMap)

<a id="interface-readNote"></a>

**`readNote`** · `ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/read.ts`](notes/read.ts.md#interface-readNote)

<a id="interface-readNoteVersions"></a>

**`readNoteVersions`** · `ts/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/read.ts`](notes/read.ts.md#interface-readNoteVersions)

<a id="interface-readPage"></a>

**`readPage`** · `ts/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`ts/pages/page.ts`](pages/page.ts.md#interface-readPage)

<a id="interface-readRepositoryIndex"></a>

**`readRepositoryIndex`** · `ts/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`ts/views/views.ts`](views/views.ts.md#interface-readRepositoryIndex)

<a id="interface-readWriterGuidance"></a>

**`readWriterGuidance`** · `ts/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/guidance.ts`](notes/guidance.ts.md#interface-readWriterGuidance)

<a id="interface-readWriterInstructions"></a>

**`readWriterInstructions`** · `ts/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/guidance.ts`](notes/guidance.ts.md#interface-readWriterInstructions)

<a id="interface-renderMap"></a>

**`renderMap`** · `ts/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`ts/render/render.ts`](render/render.ts.md#interface-renderMap)

<a id="interface-renderMapViews"></a>

**`renderMapViews`** · `ts/index.ts:17` · re-export · ×0 files · ×0 uses

Defined in [`ts/views/render.ts`](views/render.ts.md#interface-renderMapViews)

<a id="interface-renderNote"></a>

**`renderNote`** · `ts/index.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/render.ts`](notes/render.ts.md#interface-renderNote)

<a id="interface-renderPage"></a>

**`renderPage`** · `ts/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`ts/pages/render.ts`](pages/render.ts.md#interface-renderPage)

<a id="interface-renderRepositoryIndex"></a>

**`renderRepositoryIndex`** · `ts/index.ts:17` · re-export · ×0 files · ×0 uses

Defined in [`ts/views/render.ts`](views/render.ts.md#interface-renderRepositoryIndex)

<a id="interface-writeNote"></a>

**`writeNote`** · `ts/index.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`ts/notes/write.ts`](notes/write.ts.md#interface-writeNote)

<a id="interface-writeOverview"></a>

**`writeOverview`** · `ts/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`ts/pages/page.ts`](pages/page.ts.md#interface-writeOverview)
