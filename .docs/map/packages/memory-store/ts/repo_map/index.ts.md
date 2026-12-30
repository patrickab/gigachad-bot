# `packages/memory-store/ts/repo_map/index.ts`

Public library surface of the repository map: what other packages can import from it.

Other programs, such as the agent factory, read and write the map through this file, imported as `memory-store/repo-map`. It gathers the operations for notes, directory overviews, views, folder IDs (short names for directories) and the addresses that resolve them, file usage (who uses a file's exports), rendering and store lookup, and holds no logic of its own.

Consumes:
- The map's own modules, whose names it passes on unchanged

Provides:
- The supported way to use the map from code; anything not exported here is internal

Invariants:
- The browser viewer is neither exported nor loaded from here

Facts:
- Removing or renaming an export breaks callers outside this directory, so it is a contract change
- Test selection (affected tests) is not exported here; `repo-map affected-tests` offers it
- Filling the map through agents is not reachable through the library, only through the `repo-map populate` command

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/folder-ids.ts`](folder-ids.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md)
- [`packages/memory-store/ts/repo_map/map-addresses.ts`](map-addresses.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/render/render.ts`](render/render.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/usage.ts`](usage.ts.md)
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
| [`KnownRepository`](store.ts.md#interface-KnownRepository) | re-export | ×8 | ×16 | from packages/memory-store/ts/repo_map/store.ts | `packages/memory-store/ts/repo_map/index.ts:32` |
| [`FileState`](notes/types.ts.md#interface-FileState) | re-export | ×7 | ×19 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:38` |
| [`DirectoryView`](notes/types.ts.md#interface-DirectoryView) | re-export | ×4 | ×7 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:34` |
| [`FileView`](notes/types.ts.md#interface-FileView) | re-export | ×4 | ×9 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:40` |
| [`listRepositories`](store.ts.md#interface-listRepositories) | re-export | ×4 | ×4 | from packages/memory-store/ts/repo_map/store.ts | `packages/memory-store/ts/repo_map/index.ts:32` |
| [`readRepository`](notes/snapshot.ts.md#interface-readRepository) | re-export | ×4 | ×5 | from packages/memory-store/ts/repo_map/notes/snapshot.ts | `packages/memory-store/ts/repo_map/index.ts:5` |
| [`DirectoryPath`](types.ts.md#interface-DirectoryPath) | re-export | ×2 | ×3 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:48` |
| [`Overview`](types.ts.md#interface-Overview) | re-export | ×2 | ×3 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:49` |
| [`RepositorySnapshot`](notes/types.ts.md#interface-RepositorySnapshot) | re-export | ×2 | ×8 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:43` |
| [`resolveStore`](store.ts.md#interface-resolveStore) | re-export | ×2 | ×2 | from packages/memory-store/ts/repo_map/store.ts | `packages/memory-store/ts/repo_map/index.ts:32` |
| [`DirectoryFull`](views/types.ts.md#interface-DirectoryFull) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:18` |
| [`DirectoryMapView`](views/types.ts.md#interface-DirectoryMapView) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:19` |
| [`FileEntry`](notes/types.ts.md#interface-FileEntry) | re-export | ×1 | ×4 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:35` |
| [`FileInterface`](notes/types.ts.md#interface-FileInterface) | re-export | ×1 | ×5 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:36` |
| [`FileMapView`](views/types.ts.md#interface-FileMapView) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:21` |
| [`FileNote`](notes/types.ts.md#interface-FileNote) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:37` |
| [`FileStatus`](notes/types.ts.md#interface-FileStatus) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:39` |
| [`MapViewRequest`](views/types.ts.md#interface-MapViewRequest) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:24` |
| [`NoteRead`](notes/types.ts.md#interface-NoteRead) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:41` |
| [`RenderResult`](render/render.ts.md#interface-RenderResult) | re-export | ×1 | ×2 | from packages/memory-store/ts/repo_map/render/render.ts | `packages/memory-store/ts/repo_map/index.ts:30` |
| [`ResolvedStore`](store.ts.md#interface-ResolvedStore) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/store.ts | `packages/memory-store/ts/repo_map/index.ts:32` |
| [`StaleReason`](types.ts.md#interface-StaleReason) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:50` |
| [`StoreOptions`](types.ts.md#interface-StoreOptions) | re-export | ×1 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:51` |
| [`directoryMapViewOf`](views/views.ts.md#interface-directoryMapViewOf) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:12` |
| [`headCommit`](git.ts.md#interface-headCommit) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/git.ts | `packages/memory-store/ts/repo_map/index.ts:45` |
| [`noteStates`](notes/read.ts.md#interface-noteStates) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/read.ts | `packages/memory-store/ts/repo_map/index.ts:3` |
| [`readDirectories`](notes/snapshot.ts.md#interface-readDirectories) | re-export | ×1 | ×4 | from packages/memory-store/ts/repo_map/notes/snapshot.ts | `packages/memory-store/ts/repo_map/index.ts:5` |
| [`renderMap`](render/render.ts.md#interface-renderMap) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/render/render.ts | `packages/memory-store/ts/repo_map/index.ts:30` |
| [`renderMapViews`](views/render.ts.md#interface-renderMapViews) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/views/render.ts | `packages/memory-store/ts/repo_map/index.ts:13` |
| [`repoStoreName`](git.ts.md#interface-repoStoreName) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/git.ts | `packages/memory-store/ts/repo_map/index.ts:45` |
| [`writeNote`](notes/write.ts.md#interface-writeNote) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/notes/write.ts | `packages/memory-store/ts/repo_map/index.ts:4` |
| [`writeOverview`](pages/page.ts.md#interface-writeOverview) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/pages/page.ts | `packages/memory-store/ts/repo_map/index.ts:2` |
| [`Author`](types.ts.md#interface-Author) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:47` |
| [`DirectoriesRead`](notes/snapshot.ts.md#interface-DirectoriesRead) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/snapshot.ts | `packages/memory-store/ts/repo_map/index.ts:5` |
| [`DirectoryState`](views/types.ts.md#interface-DirectoryState) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:20` |
| [`ExportUsage`](usage.ts.md#interface-ExportUsage) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/usage.ts | `packages/memory-store/ts/repo_map/index.ts:16` |
| [`FileUsage`](usage.ts.md#interface-FileUsage) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/usage.ts | `packages/memory-store/ts/repo_map/index.ts:16` |
| [`MapAddress`](map-addresses.ts.md#interface-MapAddress) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/map-addresses.ts | `packages/memory-store/ts/repo_map/index.ts:15` |
| [`MapDetail`](views/types.ts.md#interface-MapDetail) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:22` |
| [`MapViewEntry`](views/types.ts.md#interface-MapViewEntry) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:23` |
| [`NOTE_READER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_READER_GUIDANCE) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/guidance.ts | `packages/memory-store/ts/repo_map/index.ts:9` |
| [`NOTE_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-NOTE_WRITER_GUIDANCE) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/guidance.ts | `packages/memory-store/ts/repo_map/index.ts:7` |
| [`NoteText`](notes/types.ts.md#interface-NoteText) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/types.ts | `packages/memory-store/ts/repo_map/index.ts:42` |
| [`OVERVIEW_WRITER_GUIDANCE`](notes/guidance.ts.md#interface-OVERVIEW_WRITER_GUIDANCE) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/guidance.ts | `packages/memory-store/ts/repo_map/index.ts:8` |
| [`RepositoryIndex`](views/types.ts.md#interface-RepositoryIndex) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:25` |
| [`TestDirectoryFile`](views/types.ts.md#interface-TestDirectoryFile) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:26` |
| [`TestDirectoryView`](views/types.ts.md#interface-TestDirectoryView) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:27` |
| [`TestFileView`](views/types.ts.md#interface-TestFileView) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/types.ts | `packages/memory-store/ts/repo_map/index.ts:28` |
| [`WriteResult`](types.ts.md#interface-WriteResult) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/types.ts | `packages/memory-store/ts/repo_map/index.ts:52` |
| [`confirmNotes`](notes/write.ts.md#interface-confirmNotes) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/write.ts | `packages/memory-store/ts/repo_map/index.ts:4` |
| [`confirmOverview`](pages/page.ts.md#interface-confirmOverview) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/pages/page.ts | `packages/memory-store/ts/repo_map/index.ts:2` |
| [`directoriesWithId`](folder-ids.ts.md#interface-directoriesWithId) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/folder-ids.ts | `packages/memory-store/ts/repo_map/index.ts:14` |
| [`folderIdsOf`](folder-ids.ts.md#interface-folderIdsOf) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/folder-ids.ts | `packages/memory-store/ts/repo_map/index.ts:14` |
| [`isRenderedPath`](module-map/tree.ts.md#interface-isRenderedPath) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/module-map/tree.ts | `packages/memory-store/ts/repo_map/index.ts:31` |
| [`readFileUsages`](usage.ts.md#interface-readFileUsages) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/usage.ts | `packages/memory-store/ts/repo_map/index.ts:16` |
| [`readHeaders`](notes/read.ts.md#interface-readHeaders) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/read.ts | `packages/memory-store/ts/repo_map/index.ts:3` |
| [`readMapViews`](views/views.ts.md#interface-readMapViews) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:12` |
| [`readNote`](notes/read.ts.md#interface-readNote) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/read.ts | `packages/memory-store/ts/repo_map/index.ts:3` |
| [`readRepositoryIndex`](views/views.ts.md#interface-readRepositoryIndex) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:12` |
| [`readWriterInstructions`](notes/guidance.ts.md#interface-readWriterInstructions) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/guidance.ts | `packages/memory-store/ts/repo_map/index.ts:10` |
| [`renderFileUsages`](views/render.ts.md#interface-renderFileUsages) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/render.ts | `packages/memory-store/ts/repo_map/index.ts:13` |
| [`renderOverview`](views/render.ts.md#interface-renderOverview) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/render.ts | `packages/memory-store/ts/repo_map/index.ts:13` |
| [`renderRepositoryIndex`](views/render.ts.md#interface-renderRepositoryIndex) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/render.ts | `packages/memory-store/ts/repo_map/index.ts:13` |
| [`repositoryIndexOf`](views/views.ts.md#interface-repositoryIndexOf) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:12` |
| [`resolveMapAddresses`](map-addresses.ts.md#interface-resolveMapAddresses) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/map-addresses.ts | `packages/memory-store/ts/repo_map/index.ts:15` |
| [`subtreeIndexOf`](views/views.ts.md#interface-subtreeIndexOf) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/views/views.ts | `packages/memory-store/ts/repo_map/index.ts:12` |
| [`writeNotes`](notes/write.ts.md#interface-writeNotes) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/notes/write.ts | `packages/memory-store/ts/repo_map/index.ts:4` |

<a id="interface-KnownRepository"></a>

**`KnownRepository`** · `packages/memory-store/ts/repo_map/index.ts:32` · re-export · ×8 files · ×16 uses

Defined in [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md#interface-KnownRepository)

<a id="interface-FileState"></a>

**`FileState`** · `packages/memory-store/ts/repo_map/index.ts:38` · re-export · ×7 files · ×19 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileState)

<a id="interface-DirectoryView"></a>

**`DirectoryView`** · `packages/memory-store/ts/repo_map/index.ts:34` · re-export · ×4 files · ×7 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-DirectoryView)

<a id="interface-FileView"></a>

**`FileView`** · `packages/memory-store/ts/repo_map/index.ts:40` · re-export · ×4 files · ×9 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileView)

<a id="interface-listRepositories"></a>

**`listRepositories`** · `packages/memory-store/ts/repo_map/index.ts:32` · re-export · ×4 files · ×4 uses

Defined in [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md#interface-listRepositories)

<a id="interface-readRepository"></a>

**`readRepository`** · `packages/memory-store/ts/repo_map/index.ts:5` · re-export · ×4 files · ×5 uses

Defined in [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md#interface-readRepository)

<a id="interface-DirectoryPath"></a>

**`DirectoryPath`** · `packages/memory-store/ts/repo_map/index.ts:48` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-DirectoryPath)

<a id="interface-Overview"></a>

**`Overview`** · `packages/memory-store/ts/repo_map/index.ts:49` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-Overview)

<a id="interface-RepositorySnapshot"></a>

**`RepositorySnapshot`** · `packages/memory-store/ts/repo_map/index.ts:43` · re-export · ×2 files · ×8 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-RepositorySnapshot)

<a id="interface-resolveStore"></a>

**`resolveStore`** · `packages/memory-store/ts/repo_map/index.ts:32` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md#interface-resolveStore)

<a id="interface-DirectoryFull"></a>

**`DirectoryFull`** · `packages/memory-store/ts/repo_map/index.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-DirectoryFull)

<a id="interface-DirectoryMapView"></a>

**`DirectoryMapView`** · `packages/memory-store/ts/repo_map/index.ts:19` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-DirectoryMapView)

<a id="interface-FileEntry"></a>

**`FileEntry`** · `packages/memory-store/ts/repo_map/index.ts:35` · re-export · ×1 files · ×4 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileEntry)

<a id="interface-FileInterface"></a>

**`FileInterface`** · `packages/memory-store/ts/repo_map/index.ts:36` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileInterface)

<a id="interface-FileMapView"></a>

**`FileMapView`** · `packages/memory-store/ts/repo_map/index.ts:21` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-FileMapView)

<a id="interface-FileNote"></a>

**`FileNote`** · `packages/memory-store/ts/repo_map/index.ts:37` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileNote)

<a id="interface-FileStatus"></a>

**`FileStatus`** · `packages/memory-store/ts/repo_map/index.ts:39` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-FileStatus)

<a id="interface-MapViewRequest"></a>

**`MapViewRequest`** · `packages/memory-store/ts/repo_map/index.ts:24` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-MapViewRequest)

<a id="interface-NoteRead"></a>

**`NoteRead`** · `packages/memory-store/ts/repo_map/index.ts:41` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NoteRead)

<a id="interface-RenderResult"></a>

**`RenderResult`** · `packages/memory-store/ts/repo_map/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/render/render.ts`](render/render.ts.md#interface-RenderResult)

<a id="interface-ResolvedStore"></a>

**`ResolvedStore`** · `packages/memory-store/ts/repo_map/index.ts:32` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md#interface-ResolvedStore)

<a id="interface-StaleReason"></a>

**`StaleReason`** · `packages/memory-store/ts/repo_map/index.ts:50` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-StaleReason)

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `packages/memory-store/ts/repo_map/index.ts:51` · re-export · ×1 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-StoreOptions)

<a id="interface-directoryMapViewOf"></a>

**`directoryMapViewOf`** · `packages/memory-store/ts/repo_map/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-directoryMapViewOf)

<a id="interface-headCommit"></a>

**`headCommit`** · `packages/memory-store/ts/repo_map/index.ts:45` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md#interface-headCommit)

<a id="interface-noteStates"></a>

**`noteStates`** · `packages/memory-store/ts/repo_map/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md#interface-noteStates)

<a id="interface-readDirectories"></a>

**`readDirectories`** · `packages/memory-store/ts/repo_map/index.ts:5` · re-export · ×1 files · ×4 uses

Defined in [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md#interface-readDirectories)

<a id="interface-renderMap"></a>

**`renderMap`** · `packages/memory-store/ts/repo_map/index.ts:30` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/render/render.ts`](render/render.ts.md#interface-renderMap)

<a id="interface-renderMapViews"></a>

**`renderMapViews`** · `packages/memory-store/ts/repo_map/index.ts:13` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md#interface-renderMapViews)

<a id="interface-repoStoreName"></a>

**`repoStoreName`** · `packages/memory-store/ts/repo_map/index.ts:45` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md#interface-repoStoreName)

<a id="interface-writeNote"></a>

**`writeNote`** · `packages/memory-store/ts/repo_map/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md#interface-writeNote)

<a id="interface-writeOverview"></a>

**`writeOverview`** · `packages/memory-store/ts/repo_map/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md#interface-writeOverview)

<a id="interface-Author"></a>

**`Author`** · `packages/memory-store/ts/repo_map/index.ts:47` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-Author)

<a id="interface-DirectoriesRead"></a>

**`DirectoriesRead`** · `packages/memory-store/ts/repo_map/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md#interface-DirectoriesRead)

<a id="interface-DirectoryState"></a>

**`DirectoryState`** · `packages/memory-store/ts/repo_map/index.ts:20` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-DirectoryState)

<a id="interface-ExportUsage"></a>

**`ExportUsage`** · `packages/memory-store/ts/repo_map/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/usage.ts`](usage.ts.md#interface-ExportUsage)

<a id="interface-FileUsage"></a>

**`FileUsage`** · `packages/memory-store/ts/repo_map/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/usage.ts`](usage.ts.md#interface-FileUsage)

<a id="interface-MapAddress"></a>

**`MapAddress`** · `packages/memory-store/ts/repo_map/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/map-addresses.ts`](map-addresses.ts.md#interface-MapAddress)

<a id="interface-MapDetail"></a>

**`MapDetail`** · `packages/memory-store/ts/repo_map/index.ts:22` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-MapDetail)

<a id="interface-MapViewEntry"></a>

**`MapViewEntry`** · `packages/memory-store/ts/repo_map/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-MapViewEntry)

<a id="interface-NOTE_READER_GUIDANCE"></a>

**`NOTE_READER_GUIDANCE`** · `packages/memory-store/ts/repo_map/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md#interface-NOTE_READER_GUIDANCE)

<a id="interface-NOTE_WRITER_GUIDANCE"></a>

**`NOTE_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/index.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md#interface-NOTE_WRITER_GUIDANCE)

<a id="interface-NoteText"></a>

**`NoteText`** · `packages/memory-store/ts/repo_map/index.ts:42` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md#interface-NoteText)

<a id="interface-OVERVIEW_WRITER_GUIDANCE"></a>

**`OVERVIEW_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md#interface-OVERVIEW_WRITER_GUIDANCE)

<a id="interface-RepositoryIndex"></a>

**`RepositoryIndex`** · `packages/memory-store/ts/repo_map/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-RepositoryIndex)

<a id="interface-TestDirectoryFile"></a>

**`TestDirectoryFile`** · `packages/memory-store/ts/repo_map/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-TestDirectoryFile)

<a id="interface-TestDirectoryView"></a>

**`TestDirectoryView`** · `packages/memory-store/ts/repo_map/index.ts:27` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-TestDirectoryView)

<a id="interface-TestFileView"></a>

**`TestFileView`** · `packages/memory-store/ts/repo_map/index.ts:28` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/types.ts`](views/types.ts.md#interface-TestFileView)

<a id="interface-WriteResult"></a>

**`WriteResult`** · `packages/memory-store/ts/repo_map/index.ts:52` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md#interface-WriteResult)

<a id="interface-confirmNotes"></a>

**`confirmNotes`** · `packages/memory-store/ts/repo_map/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md#interface-confirmNotes)

<a id="interface-confirmOverview"></a>

**`confirmOverview`** · `packages/memory-store/ts/repo_map/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md#interface-confirmOverview)

<a id="interface-directoriesWithId"></a>

**`directoriesWithId`** · `packages/memory-store/ts/repo_map/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/folder-ids.ts`](folder-ids.ts.md#interface-directoriesWithId)

<a id="interface-folderIdsOf"></a>

**`folderIdsOf`** · `packages/memory-store/ts/repo_map/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/folder-ids.ts`](folder-ids.ts.md#interface-folderIdsOf)

<a id="interface-isRenderedPath"></a>

**`isRenderedPath`** · `packages/memory-store/ts/repo_map/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md#interface-isRenderedPath)

<a id="interface-readFileUsages"></a>

**`readFileUsages`** · `packages/memory-store/ts/repo_map/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/usage.ts`](usage.ts.md#interface-readFileUsages)

<a id="interface-readHeaders"></a>

**`readHeaders`** · `packages/memory-store/ts/repo_map/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md#interface-readHeaders)

<a id="interface-readMapViews"></a>

**`readMapViews`** · `packages/memory-store/ts/repo_map/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-readMapViews)

<a id="interface-readNote"></a>

**`readNote`** · `packages/memory-store/ts/repo_map/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md#interface-readNote)

<a id="interface-readRepositoryIndex"></a>

**`readRepositoryIndex`** · `packages/memory-store/ts/repo_map/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-readRepositoryIndex)

<a id="interface-readWriterInstructions"></a>

**`readWriterInstructions`** · `packages/memory-store/ts/repo_map/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/guidance.ts`](notes/guidance.ts.md#interface-readWriterInstructions)

<a id="interface-renderFileUsages"></a>

**`renderFileUsages`** · `packages/memory-store/ts/repo_map/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md#interface-renderFileUsages)

<a id="interface-renderOverview"></a>

**`renderOverview`** · `packages/memory-store/ts/repo_map/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md#interface-renderOverview)

<a id="interface-renderRepositoryIndex"></a>

**`renderRepositoryIndex`** · `packages/memory-store/ts/repo_map/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md#interface-renderRepositoryIndex)

<a id="interface-repositoryIndexOf"></a>

**`repositoryIndexOf`** · `packages/memory-store/ts/repo_map/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-repositoryIndexOf)

<a id="interface-resolveMapAddresses"></a>

**`resolveMapAddresses`** · `packages/memory-store/ts/repo_map/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/map-addresses.ts`](map-addresses.ts.md#interface-resolveMapAddresses)

<a id="interface-subtreeIndexOf"></a>

**`subtreeIndexOf`** · `packages/memory-store/ts/repo_map/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md#interface-subtreeIndexOf)

<a id="interface-writeNotes"></a>

**`writeNotes`** · `packages/memory-store/ts/repo_map/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/notes/write.ts`](notes/write.ts.md#interface-writeNotes)
