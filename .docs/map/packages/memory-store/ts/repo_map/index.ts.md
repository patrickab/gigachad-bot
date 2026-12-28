# `packages/memory-store/ts/repo_map/index.ts`

Public library surface of the repository map: what other packages can import from it.

Other programs, such as the agent factory, read and write the map through this file, imported as `memory-store/repo-map`. It gathers the operations for notes, directory overviews, views, rendering, test selection and store lookup and holds no logic of its own.

Consumes:
- The map's own modules, whose names it passes on unchanged

Provides:
- The supported way to use the map from code; anything not exported here is internal

Invariants:
- The browser viewer is neither exported nor loaded from here

Facts:
- Removing or renaming an export breaks callers outside this directory, so it is a contract change
- `index.test.ts` lists the contract functions the entry must offer
- Filling the map through agents is not reachable through the library, only through the `repo-map populate` command

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](notes/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/render/render.ts`](render/render.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/repository.ts`](cli/repository.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](populate/fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](populate/overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](populate/report.ts.md)
- [`packages/memory-store/ts/repo_map/populate/test-support.ts`](populate/test-support.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/directory-views.ts`](scouting/directory-views.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](visualize/client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client.ts`](visualize/client.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](visualize/client/app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts`](visualize/client/canvas-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas.ts`](visualize/client/canvas.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/data.ts`](visualize/client/data.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts`](visualize/client/palette-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](visualize/client/sidebar.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts`](visualize/client/test-fixtures.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`](visualize/client/wiki-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/export.ts`](visualize/export.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](visualize/graph.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/server.ts`](visualize/server.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](visualize/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KnownRepository`](store.ts.md#interface-KnownRepository) | re-export | ×8 | ×17 | from packages/memory-store/ts/repo_map/store.ts | `packages/memory-store/ts/repo_map/index.ts:32` |
| [`FileState`](notes/types.ts.md#interface-FileState) | re-export | ×7 | ×19 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:39` |
| [`DirectoryView`](notes/types.ts.md#interface-DirectoryView) | re-export | ×4 | ×7 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:35` |
| [`FileView`](notes/types.ts.md#interface-FileView) | re-export | ×4 | ×9 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:41` |
| [`listRepositories`](store.ts.md#interface-listRepositories) | re-export | ×4 | ×4 | from packages/memory-store/ts/repo_map/store.ts | `packages/memory-store/ts/repo_map/index.ts:32` |
| [`readRepository`](notes/snapshot.ts.md#interface-readRepository) | re-export | ×4 | ×7 | from packages/memory-store/ts/repo_map/notes/snapshot.ts | `packages/memory-store/ts/repo_map/index.ts:6` |
| [`DirectoryMapView`](views/types.ts.md#interface-DirectoryMapView) | re-export | ×2 | ×3 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:18` |
| [`Overview`](types.ts.md#interface-Overview) | re-export | ×2 | ×3 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:60` |
| [`RepositorySnapshot`](notes/types.ts.md#interface-RepositorySnapshot) | re-export | ×2 | ×7 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:51` |
| [`repoStoreName`](git.ts.md#interface-repoStoreName) | re-export | ×2 | ×2 | from packages/memory-store/ts/repo_map/git.ts | `packages/memory-store/ts/repo_map/index.ts:54` |
| [`resolveStore`](store.ts.md#interface-resolveStore) | re-export | ×2 | ×2 | from packages/memory-store/ts/repo_map/store.ts | `packages/memory-store/ts/repo_map/index.ts:32` |
| [`DirectoryFull`](views/types.ts.md#interface-DirectoryFull) | re-export | ×1 | ×3 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:17` |
| [`FileEntry`](notes/types.ts.md#interface-FileEntry) | re-export | ×1 | ×4 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:36` |
| [`FileInterface`](notes/types.ts.md#interface-FileInterface) | re-export | ×1 | ×5 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:37` |
| [`FileMapView`](views/types.ts.md#interface-FileMapView) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:20` |
| [`FileNote`](notes/types.ts.md#interface-FileNote) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:38` |
| [`FileStatus`](notes/types.ts.md#interface-FileStatus) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:40` |
| [`MapViewEntry`](views/types.ts.md#interface-MapViewEntry) | re-export | ×1 | ×2 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:24` |
| [`MapViewRequest`](views/types.ts.md#interface-MapViewRequest) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:25` |
| [`NoteRead`](notes/types.ts.md#interface-NoteRead) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:43` |
| [`RenderResult`](render/render.ts.md#interface-RenderResult) | re-export | ×1 | ×2 | from packages/memory-store/ts/repo_map/render/render.ts | `packages/memory-store/ts/repo_map/index.ts:29` |
| [`ResolvedStore`](store.ts.md#interface-ResolvedStore) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/store.ts | `packages/memory-store/ts/repo_map/index.ts:32` |
| [`StaleReason`](types.ts.md#interface-StaleReason) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:67` |
| [`StoreOptions`](types.ts.md#interface-StoreOptions) | re-export | ×1 | ×2 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:68` |
| [`directoryMapViewOf`](views/views.ts.md#interface-directoryMapViewOf) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:14` |
| [`headCommit`](git.ts.md#interface-headCommit) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/git.ts | `packages/memory-store/ts/repo_map/index.ts:54` |
| [`noteStates`](notes/read.ts.md#interface-noteStates) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/read.ts | `packages/memory-store/ts/repo_map/index.ts:3` |
| [`readDirectories`](notes/snapshot.ts.md#interface-readDirectories) | re-export | ×1 | ×4 | from packages/memory-store/ts/repo_map/notes/snapshot.ts | `packages/memory-store/ts/repo_map/index.ts:6` |
| [`readMapViews`](views/views.ts.md#interface-readMapViews) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:14` |
| [`renderMap`](render/render.ts.md#interface-renderMap) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/render/render.ts | `packages/memory-store/ts/repo_map/index.ts:29` |
| [`renderMapViews`](views/render.ts.md#interface-renderMapViews) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/render.ts | `packages/memory-store/ts/repo_map/index.ts:15` |
| [`writeNote`](notes/write.ts.md#interface-writeNote) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/write.ts | `packages/memory-store/ts/repo_map/index.ts:4` |
| [`writeOverview`](pages/page.ts.md#interface-writeOverview) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/pages/page.ts | `packages/memory-store/ts/repo_map/index.ts:2` |
| [`AffectedTests`](affected-tests.ts.md#interface-AffectedTests) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/affected-tests.ts | `packages/memory-store/ts/repo_map/index.ts:31` |
| [`AffectedTestsRequest`](affected-tests.ts.md#interface-AffectedTestsRequest) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/affected-tests.ts | `packages/memory-store/ts/repo_map/index.ts:31` |
| [`Author`](types.ts.md#interface-Author) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:57` |
| [`ChangeRow`](types.ts.md#interface-ChangeRow) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:58` |
| [`ContentHash`](notes/types.ts.md#interface-ContentHash) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:34` |
| [`DirectoriesRead`](notes/snapshot.ts.md#interface-DirectoriesRead) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/snapshot.ts | `packages/memory-store/ts/repo_map/index.ts:6` |
| [`DirectoryPath`](types.ts.md#interface-DirectoryPath) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:59` |
| [`DirectoryState`](views/types.ts.md#interface-DirectoryState) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:19` |
| [`IndexDirectory`](views/types.ts.md#interface-IndexDirectory) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:21` |
| [`IndexFile`](views/types.ts.md#interface-IndexFile) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:22` |
| [`InterfaceKind`](notes/types.ts.md#interface-InterfaceKind) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:42` |
| [`MapDetail`](views/types.ts.md#interface-MapDetail) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:23` |
| [`NOTE_READER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_READER_GUIDANCE) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/guidance.ts | `packages/memory-store/ts/repo_map/index.ts:10` |
| [`NOTE_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_WRITER_GUIDANCE) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/guidance.ts | `packages/memory-store/ts/repo_map/index.ts:8` |
| [`NoteText`](notes/types.ts.md#interface-NoteText) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:44` |
| [`NoteVersion`](notes/types.ts.md#interface-NoteVersion) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:45` |
| [`NoteWrite`](notes/types.ts.md#interface-NoteWrite) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:46` |
| [`NoteWriteResult`](notes/types.ts.md#interface-NoteWriteResult) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:47` |
| [`NotesConfirm`](notes/types.ts.md#interface-NotesConfirm) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:48` |
| [`NotesReadOptions`](notes/types.ts.md#interface-NotesReadOptions) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:49` |
| [`NotesWrite`](notes/types.ts.md#interface-NotesWrite) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:50` |
| [`OVERVIEW_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-OVERVIEW_WRITER_GUIDANCE) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/guidance.ts | `packages/memory-store/ts/repo_map/index.ts:9` |
| [`OverviewConfirm`](types.ts.md#interface-OverviewConfirm) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:61` |
| [`OverviewParts`](types.ts.md#interface-OverviewParts) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:62` |
| [`OverviewPartsWrite`](types.ts.md#interface-OverviewPartsWrite) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:63` |
| [`OverviewVersion`](types.ts.md#interface-OverviewVersion) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:64` |
| [`OverviewWrite`](types.ts.md#interface-OverviewWrite) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:65` |
| [`PageFile`](types.ts.md#interface-PageFile) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:66` |
| [`RenderOptions`](render/render.ts.md#interface-RenderOptions) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/render/render.ts | `packages/memory-store/ts/repo_map/index.ts:29` |
| [`RepoMapError`](types.ts.md#interface-RepoMapError) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:56` |
| [`RepositoryIndex`](views/types.ts.md#interface-RepositoryIndex) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:26` |
| [`SnapshotDiagnostics`](notes/types.ts.md#interface-SnapshotDiagnostics) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:52` |
| [`UnknownMapPath`](views/types.ts.md#interface-UnknownMapPath) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:27` |
| [`WriteResult`](types.ts.md#interface-WriteResult) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:69` |
| [`affectedTests`](affected-tests.ts.md#interface-affectedTests) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/affected-tests.ts | `packages/memory-store/ts/repo_map/index.ts:31` |
| [`confirmNotes`](notes/write.ts.md#interface-confirmNotes) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/write.ts | `packages/memory-store/ts/repo_map/index.ts:4` |
| [`confirmOverview`](pages/page.ts.md#interface-confirmOverview) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/pages/page.ts | `packages/memory-store/ts/repo_map/index.ts:2` |
| [`isRenderedPath`](module-map/tree.ts.md#interface-isRenderedPath) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/module-map/tree.ts | `packages/memory-store/ts/repo_map/index.ts:30` |
| [`readNote`](notes/read.ts.md#interface-readNote) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/read.ts | `packages/memory-store/ts/repo_map/index.ts:3` |
| [`readNoteVersions`](notes/read.ts.md#interface-readNoteVersions) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/read.ts | `packages/memory-store/ts/repo_map/index.ts:3` |
| [`readRepositoryIndex`](views/views.ts.md#interface-readRepositoryIndex) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:14` |
| [`readWriterGuidance`](notes/guidance.ts.md#interface-readWriterGuidance) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/guidance.ts | `packages/memory-store/ts/repo_map/index.ts:12` |
| [`readWriterInstructions`](notes/guidance.ts.md#interface-readWriterInstructions) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/guidance.ts | `packages/memory-store/ts/repo_map/index.ts:11` |
| [`renderNote`](notes/render.ts.md#interface-renderNote) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/render.ts | `packages/memory-store/ts/repo_map/index.ts:5` |
| [`renderOverview`](views/render.ts.md#interface-renderOverview) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/render.ts | `packages/memory-store/ts/repo_map/index.ts:15` |
| [`renderRepositoryIndex`](views/render.ts.md#interface-renderRepositoryIndex) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/render.ts | `packages/memory-store/ts/repo_map/index.ts:15` |
| [`repositoryIndexOf`](views/views.ts.md#interface-repositoryIndexOf) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:14` |
| [`subtreeIndexOf`](views/views.ts.md#interface-subtreeIndexOf) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:14` |
| [`writeNotes`](notes/write.ts.md#interface-writeNotes) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/write.ts | `packages/memory-store/ts/repo_map/index.ts:4` |

<a id="interface-KnownRepository"></a>

**`KnownRepository`** · `packages/memory-store/ts/repo_map/index.ts:32` · re-export · ×8 files · ×17 uses

Defined in [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md#interface-KnownRepository)

<a id="interface-FileState"></a>

**`FileState`** · `packages/memory-store/ts/repo_map/index.ts:39` · re-export · ×7 files · ×19 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileState)

<a id="interface-DirectoryView"></a>

**`DirectoryView`** · `packages/memory-store/ts/repo_map/index.ts:35` · re-export · ×4 files · ×7 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-DirectoryView)

<a id="interface-FileView"></a>

**`FileView`** · `packages/memory-store/ts/repo_map/index.ts:41` · re-export · ×4 files · ×9 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileView)

<a id="interface-listRepositories"></a>

**`listRepositories`** · `packages/memory-store/ts/repo_map/index.ts:32` · re-export · ×4 files · ×4 uses

Defined in [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md#interface-listRepositories)

<a id="interface-readRepository"></a>

**`readRepository`** · `packages/memory-store/ts/repo_map/index.ts:6` · re-export · ×4 files · ×7 uses

Defined in [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md#interface-readRepository)

<a id="interface-DirectoryMapView"></a>

**`DirectoryMapView`** · `packages/memory-store/ts/repo_map/index.ts:18` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-DirectoryMapView)

<a id="interface-Overview"></a>

**`Overview`** · `packages/memory-store/ts/repo_map/index.ts:60` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-Overview)

<a id="interface-RepositorySnapshot"></a>

**`RepositorySnapshot`** · `packages/memory-store/ts/repo_map/index.ts:51` · re-export · ×2 files · ×7 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-RepositorySnapshot)

<a id="interface-repoStoreName"></a>

**`repoStoreName`** · `packages/memory-store/ts/repo_map/index.ts:54` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md#interface-repoStoreName)

<a id="interface-resolveStore"></a>

**`resolveStore`** · `packages/memory-store/ts/repo_map/index.ts:32` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md#interface-resolveStore)

<a id="interface-DirectoryFull"></a>

**`DirectoryFull`** · `packages/memory-store/ts/repo_map/index.ts:17` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-DirectoryFull)

<a id="interface-FileEntry"></a>

**`FileEntry`** · `packages/memory-store/ts/repo_map/index.ts:36` · re-export · ×1 files · ×4 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileEntry)

<a id="interface-FileInterface"></a>

**`FileInterface`** · `packages/memory-store/ts/repo_map/index.ts:37` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileInterface)

<a id="interface-FileMapView"></a>

**`FileMapView`** · `packages/memory-store/ts/repo_map/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-FileMapView)

<a id="interface-FileNote"></a>

**`FileNote`** · `packages/memory-store/ts/repo_map/index.ts:38` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileNote)

<a id="interface-FileStatus"></a>

**`FileStatus`** · `packages/memory-store/ts/repo_map/index.ts:40` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileStatus)

<a id="interface-MapViewEntry"></a>

**`MapViewEntry`** · `packages/memory-store/ts/repo_map/index.ts:24` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-MapViewEntry)

<a id="interface-MapViewRequest"></a>

**`MapViewRequest`** · `packages/memory-store/ts/repo_map/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-MapViewRequest)

<a id="interface-NoteRead"></a>

**`NoteRead`** · `packages/memory-store/ts/repo_map/index.ts:43` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NoteRead)

<a id="interface-RenderResult"></a>

**`RenderResult`** · `packages/memory-store/ts/repo_map/index.ts:29` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/render/render.ts`](render/render.ts.md#interface-RenderResult)

<a id="interface-ResolvedStore"></a>

**`ResolvedStore`** · `packages/memory-store/ts/repo_map/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md#interface-ResolvedStore)

<a id="interface-StaleReason"></a>

**`StaleReason`** · `packages/memory-store/ts/repo_map/index.ts:67` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-StaleReason)

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `packages/memory-store/ts/repo_map/index.ts:68` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-StoreOptions)

<a id="interface-directoryMapViewOf"></a>

**`directoryMapViewOf`** · `packages/memory-store/ts/repo_map/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-directoryMapViewOf)

<a id="interface-headCommit"></a>

**`headCommit`** · `packages/memory-store/ts/repo_map/index.ts:54` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md#interface-headCommit)

<a id="interface-noteStates"></a>

**`noteStates`** · `packages/memory-store/ts/repo_map/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md#interface-noteStates)

<a id="interface-readDirectories"></a>

**`readDirectories`** · `packages/memory-store/ts/repo_map/index.ts:6` · re-export · ×1 files · ×4 uses

Defined in [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md#interface-readDirectories)

<a id="interface-readMapViews"></a>

**`readMapViews`** · `packages/memory-store/ts/repo_map/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-readMapViews)

<a id="interface-renderMap"></a>

**`renderMap`** · `packages/memory-store/ts/repo_map/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/render/render.ts`](render/render.ts.md#interface-renderMap)

<a id="interface-renderMapViews"></a>

**`renderMapViews`** · `packages/memory-store/ts/repo_map/index.ts:15` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md#interface-renderMapViews)

<a id="interface-writeNote"></a>

**`writeNote`** · `packages/memory-store/ts/repo_map/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md#interface-writeNote)

<a id="interface-writeOverview"></a>

**`writeOverview`** · `packages/memory-store/ts/repo_map/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md#interface-writeOverview)

<a id="interface-AffectedTests"></a>

**`AffectedTests`** · `packages/memory-store/ts/repo_map/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md#interface-AffectedTests)

<a id="interface-AffectedTestsRequest"></a>

**`AffectedTestsRequest`** · `packages/memory-store/ts/repo_map/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md#interface-AffectedTestsRequest)

<a id="interface-Author"></a>

**`Author`** · `packages/memory-store/ts/repo_map/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-Author)

<a id="interface-ChangeRow"></a>

**`ChangeRow`** · `packages/memory-store/ts/repo_map/index.ts:58` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-ChangeRow)

<a id="interface-ContentHash"></a>

**`ContentHash`** · `packages/memory-store/ts/repo_map/index.ts:34` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-ContentHash)

<a id="interface-DirectoriesRead"></a>

**`DirectoriesRead`** · `packages/memory-store/ts/repo_map/index.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md#interface-DirectoriesRead)

<a id="interface-DirectoryPath"></a>

**`DirectoryPath`** · `packages/memory-store/ts/repo_map/index.ts:59` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-DirectoryPath)

<a id="interface-DirectoryState"></a>

**`DirectoryState`** · `packages/memory-store/ts/repo_map/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-DirectoryState)

<a id="interface-IndexDirectory"></a>

**`IndexDirectory`** · `packages/memory-store/ts/repo_map/index.ts:21` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-IndexDirectory)

<a id="interface-IndexFile"></a>

**`IndexFile`** · `packages/memory-store/ts/repo_map/index.ts:22` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-IndexFile)

<a id="interface-InterfaceKind"></a>

**`InterfaceKind`** · `packages/memory-store/ts/repo_map/index.ts:42` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-InterfaceKind)

<a id="interface-MapDetail"></a>

**`MapDetail`** · `packages/memory-store/ts/repo_map/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-MapDetail)

<a id="interface-NOTE_READER_GUIDANCE"></a>

**`NOTE_READER_GUIDANCE`** · `packages/memory-store/ts/repo_map/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md#interface-NOTE_READER_GUIDANCE)

<a id="interface-NOTE_WRITER_GUIDANCE"></a>

**`NOTE_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md#interface-NOTE_WRITER_GUIDANCE)

<a id="interface-NoteText"></a>

**`NoteText`** · `packages/memory-store/ts/repo_map/index.ts:44` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NoteText)

<a id="interface-NoteVersion"></a>

**`NoteVersion`** · `packages/memory-store/ts/repo_map/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NoteVersion)

<a id="interface-NoteWrite"></a>

**`NoteWrite`** · `packages/memory-store/ts/repo_map/index.ts:46` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NoteWrite)

<a id="interface-NoteWriteResult"></a>

**`NoteWriteResult`** · `packages/memory-store/ts/repo_map/index.ts:47` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NoteWriteResult)

<a id="interface-NotesConfirm"></a>

**`NotesConfirm`** · `packages/memory-store/ts/repo_map/index.ts:48` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NotesConfirm)

<a id="interface-NotesReadOptions"></a>

**`NotesReadOptions`** · `packages/memory-store/ts/repo_map/index.ts:49` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NotesReadOptions)

<a id="interface-NotesWrite"></a>

**`NotesWrite`** · `packages/memory-store/ts/repo_map/index.ts:50` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NotesWrite)

<a id="interface-OVERVIEW_WRITER_GUIDANCE"></a>

**`OVERVIEW_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md#interface-OVERVIEW_WRITER_GUIDANCE)

<a id="interface-OverviewConfirm"></a>

**`OverviewConfirm`** · `packages/memory-store/ts/repo_map/index.ts:61` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-OverviewConfirm)

<a id="interface-OverviewParts"></a>

**`OverviewParts`** · `packages/memory-store/ts/repo_map/index.ts:62` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-OverviewParts)

<a id="interface-OverviewPartsWrite"></a>

**`OverviewPartsWrite`** · `packages/memory-store/ts/repo_map/index.ts:63` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-OverviewPartsWrite)

<a id="interface-OverviewVersion"></a>

**`OverviewVersion`** · `packages/memory-store/ts/repo_map/index.ts:64` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-OverviewVersion)

<a id="interface-OverviewWrite"></a>

**`OverviewWrite`** · `packages/memory-store/ts/repo_map/index.ts:65` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-OverviewWrite)

<a id="interface-PageFile"></a>

**`PageFile`** · `packages/memory-store/ts/repo_map/index.ts:66` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-PageFile)

<a id="interface-RenderOptions"></a>

**`RenderOptions`** · `packages/memory-store/ts/repo_map/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/render/render.ts`](render/render.ts.md#interface-RenderOptions)

<a id="interface-RepoMapError"></a>

**`RepoMapError`** · `packages/memory-store/ts/repo_map/index.ts:56` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-RepoMapError)

<a id="interface-RepositoryIndex"></a>

**`RepositoryIndex`** · `packages/memory-store/ts/repo_map/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-RepositoryIndex)

<a id="interface-SnapshotDiagnostics"></a>

**`SnapshotDiagnostics`** · `packages/memory-store/ts/repo_map/index.ts:52` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-SnapshotDiagnostics)

<a id="interface-UnknownMapPath"></a>

**`UnknownMapPath`** · `packages/memory-store/ts/repo_map/index.ts:27` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-UnknownMapPath)

<a id="interface-WriteResult"></a>

**`WriteResult`** · `packages/memory-store/ts/repo_map/index.ts:69` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-WriteResult)

<a id="interface-affectedTests"></a>

**`affectedTests`** · `packages/memory-store/ts/repo_map/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md#interface-affectedTests)

<a id="interface-confirmNotes"></a>

**`confirmNotes`** · `packages/memory-store/ts/repo_map/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md#interface-confirmNotes)

<a id="interface-confirmOverview"></a>

**`confirmOverview`** · `packages/memory-store/ts/repo_map/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md#interface-confirmOverview)

<a id="interface-isRenderedPath"></a>

**`isRenderedPath`** · `packages/memory-store/ts/repo_map/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md#interface-isRenderedPath)

<a id="interface-readNote"></a>

**`readNote`** · `packages/memory-store/ts/repo_map/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md#interface-readNote)

<a id="interface-readNoteVersions"></a>

**`readNoteVersions`** · `packages/memory-store/ts/repo_map/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md#interface-readNoteVersions)

<a id="interface-readRepositoryIndex"></a>

**`readRepositoryIndex`** · `packages/memory-store/ts/repo_map/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-readRepositoryIndex)

<a id="interface-readWriterGuidance"></a>

**`readWriterGuidance`** · `packages/memory-store/ts/repo_map/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md#interface-readWriterGuidance)

<a id="interface-readWriterInstructions"></a>

**`readWriterInstructions`** · `packages/memory-store/ts/repo_map/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md#interface-readWriterInstructions)

<a id="interface-renderNote"></a>

**`renderNote`** · `packages/memory-store/ts/repo_map/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/render.ts`](notes/render.ts.md#interface-renderNote)

<a id="interface-renderOverview"></a>

**`renderOverview`** · `packages/memory-store/ts/repo_map/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md#interface-renderOverview)

<a id="interface-renderRepositoryIndex"></a>

**`renderRepositoryIndex`** · `packages/memory-store/ts/repo_map/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md#interface-renderRepositoryIndex)

<a id="interface-repositoryIndexOf"></a>

**`repositoryIndexOf`** · `packages/memory-store/ts/repo_map/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-repositoryIndexOf)

<a id="interface-subtreeIndexOf"></a>

**`subtreeIndexOf`** · `packages/memory-store/ts/repo_map/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-subtreeIndexOf)

<a id="interface-writeNotes"></a>

**`writeNotes`** · `packages/memory-store/ts/repo_map/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md#interface-writeNotes)
