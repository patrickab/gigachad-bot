# `packages/memory-store/ts/repo_map/notes/types.ts`

The data shapes of file notes: states, notes, file views, interface rows, whole-map snapshots and write requests.

Consumes:
- The shared shapes of the map: authors, overviews and store options

Provides:
- The public note shapes shared by the modules that read, render and write notes; the stored form of a note and its baseline are defined with the note log

Invariants:
- Types only, no behaviour
- Note versions and content hashes are opaque: compare them for equality and pass them back as read

Facts:
- A file's summary falls back from its note to the first paragraph of its header comment as one line, so a summary does not prove that a note exists
- The optional entry and carriedFrom keys are absent when they do not apply, not null
- A summary is kept when its note is stale
- A directory view's folder ID is derived from the read's tree and never stored

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](../affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](../analysis/extract.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/python.ts`](../analysis/languages/python.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](../analysis/languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/types.ts`](../analysis/types.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](../checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](../explore/coupling.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/test-support.ts`](../module-map/test-support.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`](kept-snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/status.ts`](status.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](write.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/usage.ts`](../usage.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](../views/types.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../visualize/client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../visualize/types.ts.md)
- [`src/frontend/lib/repo-map/types.ts`](../../../../../src/frontend/lib/repo-map/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileInterface`](#interface-FileInterface) | interface | ×13 | ×35 | A name a file offers, exported or imported by another file, with its importers. | `packages/memory-store/ts/repo_map/notes/types.ts:106-130` |
| [`FileState`](#interface-FileState) | type | ×13 | ×22 |  | `packages/memory-store/ts/repo_map/notes/types.ts:5` |
| [`FileView`](#interface-FileView) | interface | ×9 | ×14 |  | `packages/memory-store/ts/repo_map/notes/types.ts:66-69` |
| [`DirectoryView`](#interface-DirectoryView) | interface | ×7 | ×10 |  | `packages/memory-store/ts/repo_map/notes/types.ts:132-137` |
| [`RepositorySnapshot`](#interface-RepositorySnapshot) | interface | ×7 | ×23 |  | `packages/memory-store/ts/repo_map/notes/types.ts:139-147` |
| [`FileEntry`](#interface-FileEntry) | interface | ×6 | ×14 |  | `packages/memory-store/ts/repo_map/notes/types.ts:53-64` |
| [`FileNote`](#interface-FileNote) | interface | ×6 | ×8 |  | `packages/memory-store/ts/repo_map/notes/types.ts:22-36` |
| [`NoteRead`](#interface-NoteRead) | interface | ×6 | ×11 |  | `packages/memory-store/ts/repo_map/notes/types.ts:71-74` |
| [`ContentHash`](#interface-ContentHash) | type | ×5 | ×18 | Opaque: pass back what a read gave. | `packages/memory-store/ts/repo_map/notes/types.ts:20` |
| [`FileStatus`](#interface-FileStatus) | type | ×5 | ×6 |  | `packages/memory-store/ts/repo_map/notes/types.ts:7-14` |
| [`InterfaceKind`](#interface-InterfaceKind) | type | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/notes/types.ts:103` |
| [`NotesReadOptions`](#interface-NotesReadOptions) | type | ×4 | ×9 | `commit`: read its tree instead of the working tree. | `packages/memory-store/ts/repo_map/notes/types.ts:77` |
| [`NoteText`](#interface-NoteText) | interface | ×3 | ×2 | The text of a note as its writer supplies it; each element of a list is one line. | `packages/memory-store/ts/repo_map/notes/types.ts:39-51` |
| [`NoteWrite`](#interface-NoteWrite) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/notes/types.ts:79-85` |
| [`NoteWriteResult`](#interface-NoteWriteResult) | type | ×1 | ×2 | `error`: why the note was refused. | `packages/memory-store/ts/repo_map/notes/types.ts:95` |
| [`NotesConfirm`](#interface-NotesConfirm) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/notes/types.ts:97-101` |
| [`NotesWrite`](#interface-NotesWrite) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/notes/types.ts:87-92` |
| [`SnapshotDiagnostics`](#interface-SnapshotDiagnostics) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/notes/types.ts:149-152` |
| [`NoteVersion`](#interface-NoteVersion) | type | ×0 | ×0 | Opaque; compare for equality only. | `packages/memory-store/ts/repo_map/notes/types.ts:17` |

<a id="interface-FileInterface"></a>

**`FileInterface`** · `packages/memory-store/ts/repo_map/notes/types.ts:106-130` · interface · ×13 files · ×35 uses

```ts
export interface FileInterface
```

A name a file offers, exported or imported by another file, with its importers.

<a id="interface-FileState"></a>

**`FileState`** · `packages/memory-store/ts/repo_map/notes/types.ts:5` · type · ×13 files · ×22 uses

```ts
export type FileState
```

<a id="interface-FileView"></a>

**`FileView`** · `packages/memory-store/ts/repo_map/notes/types.ts:66-69` · interface · ×9 files · ×14 uses

```ts
export interface FileView extends FileEntry
```

<a id="interface-DirectoryView"></a>

**`DirectoryView`** · `packages/memory-store/ts/repo_map/notes/types.ts:132-137` · interface · ×7 files · ×10 uses

```ts
export interface DirectoryView
```

<a id="interface-RepositorySnapshot"></a>

**`RepositorySnapshot`** · `packages/memory-store/ts/repo_map/notes/types.ts:139-147` · interface · ×7 files · ×23 uses

```ts
export interface RepositorySnapshot
```

<a id="interface-FileEntry"></a>

**`FileEntry`** · `packages/memory-store/ts/repo_map/notes/types.ts:53-64` · interface · ×6 files · ×14 uses

```ts
export interface FileEntry
```

<a id="interface-FileNote"></a>

**`FileNote`** · `packages/memory-store/ts/repo_map/notes/types.ts:22-36` · interface · ×6 files · ×8 uses

```ts
export interface FileNote
```

<a id="interface-NoteRead"></a>

**`NoteRead`** · `packages/memory-store/ts/repo_map/notes/types.ts:71-74` · interface · ×6 files · ×11 uses

```ts
export interface NoteRead extends FileView
```

<a id="interface-ContentHash"></a>

**`ContentHash`** · `packages/memory-store/ts/repo_map/notes/types.ts:20` · type · ×5 files · ×18 uses

```ts
export type ContentHash
```

Opaque: pass back what a read gave.

<a id="interface-FileStatus"></a>

**`FileStatus`** · `packages/memory-store/ts/repo_map/notes/types.ts:7-14` · type · ×5 files · ×6 uses

```ts
export type FileStatus
```

<a id="interface-InterfaceKind"></a>

**`InterfaceKind`** · `packages/memory-store/ts/repo_map/notes/types.ts:103` · type · ×4 files · ×5 uses

```ts
export type InterfaceKind
```

<a id="interface-NotesReadOptions"></a>

**`NotesReadOptions`** · `packages/memory-store/ts/repo_map/notes/types.ts:77` · type · ×4 files · ×9 uses

```ts
export type NotesReadOptions
```

`commit`: read its tree instead of the working tree.

<a id="interface-NoteText"></a>

**`NoteText`** · `packages/memory-store/ts/repo_map/notes/types.ts:39-51` · interface · ×3 files · ×2 uses

```ts
export interface NoteText
```

The text of a note as its writer supplies it; each element of a list is one line.

<a id="interface-NoteWrite"></a>

**`NoteWrite`** · `packages/memory-store/ts/repo_map/notes/types.ts:79-85` · interface · ×1 files · ×1 uses

```ts
export interface NoteWrite extends NoteText, Partial<StoreOptions>
```

<a id="interface-NoteWriteResult"></a>

**`NoteWriteResult`** · `packages/memory-store/ts/repo_map/notes/types.ts:95` · type · ×1 files · ×2 uses

```ts
export type NoteWriteResult
```

`error`: why the note was refused.

<a id="interface-NotesConfirm"></a>

**`NotesConfirm`** · `packages/memory-store/ts/repo_map/notes/types.ts:97-101` · interface · ×1 files · ×1 uses

```ts
export interface NotesConfirm extends Partial<StoreOptions>
```

<a id="interface-NotesWrite"></a>

**`NotesWrite`** · `packages/memory-store/ts/repo_map/notes/types.ts:87-92` · interface · ×1 files · ×1 uses

```ts
export interface NotesWrite extends Partial<StoreOptions>
```

<a id="interface-SnapshotDiagnostics"></a>

**`SnapshotDiagnostics`** · `packages/memory-store/ts/repo_map/notes/types.ts:149-152` · interface · ×1 files · ×2 uses

```ts
export interface SnapshotDiagnostics
```

<a id="interface-NoteVersion"></a>

**`NoteVersion`** · `packages/memory-store/ts/repo_map/notes/types.ts:17` · type · ×0 files · ×0 uses

```ts
export type NoteVersion
```

Opaque; compare for equality only.
