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

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](../analysis/extract.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/python.ts`](../analysis/languages/python.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](../analysis/languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/types.ts`](../analysis/types.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](../checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](../explore/coupling.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`](kept-snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/status.ts`](status.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](write.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](../views/types.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileInterface`](#interface-FileInterface) | interface | ×9 | ×31 | A name a file offers, exported or imported by another file, with its importers. | `packages/memory-store/ts/repo_map/notes/types.ts:106-130` |
| [`FileView`](#interface-FileView) | interface | ×9 | ×15 |  | `packages/memory-store/ts/repo_map/notes/types.ts:66-69` |
| [`FileState`](#interface-FileState) | type | ×8 | ×19 |  | `packages/memory-store/ts/repo_map/notes/types.ts:5` |
| [`RepositorySnapshot`](#interface-RepositorySnapshot) | interface | ×7 | ×19 |  | `packages/memory-store/ts/repo_map/notes/types.ts:137-145` |
| [`DirectoryView`](#interface-DirectoryView) | interface | ×6 | ×9 |  | `packages/memory-store/ts/repo_map/notes/types.ts:132-135` |
| [`FileNote`](#interface-FileNote) | interface | ×6 | ×7 |  | `packages/memory-store/ts/repo_map/notes/types.ts:22-36` |
| [`NoteRead`](#interface-NoteRead) | interface | ×6 | ×11 |  | `packages/memory-store/ts/repo_map/notes/types.ts:71-74` |
| [`ContentHash`](#interface-ContentHash) | type | ×5 | ×16 | Opaque: pass back what a read gave. | `packages/memory-store/ts/repo_map/notes/types.ts:20` |
| [`FileEntry`](#interface-FileEntry) | interface | ×5 | ×14 |  | `packages/memory-store/ts/repo_map/notes/types.ts:53-64` |
| [`FileStatus`](#interface-FileStatus) | type | ×5 | ×6 |  | `packages/memory-store/ts/repo_map/notes/types.ts:7-14` |
| [`InterfaceKind`](#interface-InterfaceKind) | type | ×5 | ×5 |  | `packages/memory-store/ts/repo_map/notes/types.ts:103` |
| [`NotesReadOptions`](#interface-NotesReadOptions) | type | ×4 | ×13 | `commit`: read its tree instead of the working tree. | `packages/memory-store/ts/repo_map/notes/types.ts:77` |
| [`NoteText`](#interface-NoteText) | interface | ×2 | ×1 | The text of a note as its writer supplies it; each element of a list is one line. | `packages/memory-store/ts/repo_map/notes/types.ts:39-51` |
| [`NoteWrite`](#interface-NoteWrite) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/notes/types.ts:79-85` |
| [`NoteWriteResult`](#interface-NoteWriteResult) | type | ×2 | ×2 | `error`: why the note was refused. | `packages/memory-store/ts/repo_map/notes/types.ts:95` |
| [`NotesConfirm`](#interface-NotesConfirm) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/notes/types.ts:97-101` |
| [`NotesWrite`](#interface-NotesWrite) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/notes/types.ts:87-92` |
| [`SnapshotDiagnostics`](#interface-SnapshotDiagnostics) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/notes/types.ts:147-150` |
| [`NoteVersion`](#interface-NoteVersion) | type | ×1 | ×0 | Opaque; compare for equality only. | `packages/memory-store/ts/repo_map/notes/types.ts:17` |

<a id="interface-FileInterface"></a>

**`FileInterface`** · `packages/memory-store/ts/repo_map/notes/types.ts:106-130` · interface · ×9 files · ×31 uses

```ts
export interface FileInterface
```

A name a file offers, exported or imported by another file, with its importers.

<a id="interface-FileView"></a>

**`FileView`** · `packages/memory-store/ts/repo_map/notes/types.ts:66-69` · interface · ×9 files · ×15 uses

```ts
export interface FileView extends FileEntry
```

<a id="interface-FileState"></a>

**`FileState`** · `packages/memory-store/ts/repo_map/notes/types.ts:5` · type · ×8 files · ×19 uses

```ts
export type FileState
```

<a id="interface-RepositorySnapshot"></a>

**`RepositorySnapshot`** · `packages/memory-store/ts/repo_map/notes/types.ts:137-145` · interface · ×7 files · ×19 uses

```ts
export interface RepositorySnapshot
```

<a id="interface-DirectoryView"></a>

**`DirectoryView`** · `packages/memory-store/ts/repo_map/notes/types.ts:132-135` · interface · ×6 files · ×9 uses

```ts
export interface DirectoryView
```

<a id="interface-FileNote"></a>

**`FileNote`** · `packages/memory-store/ts/repo_map/notes/types.ts:22-36` · interface · ×6 files · ×7 uses

```ts
export interface FileNote
```

<a id="interface-NoteRead"></a>

**`NoteRead`** · `packages/memory-store/ts/repo_map/notes/types.ts:71-74` · interface · ×6 files · ×11 uses

```ts
export interface NoteRead extends FileView
```

<a id="interface-ContentHash"></a>

**`ContentHash`** · `packages/memory-store/ts/repo_map/notes/types.ts:20` · type · ×5 files · ×16 uses

```ts
export type ContentHash
```

Opaque: pass back what a read gave.

<a id="interface-FileEntry"></a>

**`FileEntry`** · `packages/memory-store/ts/repo_map/notes/types.ts:53-64` · interface · ×5 files · ×14 uses

```ts
export interface FileEntry
```

<a id="interface-FileStatus"></a>

**`FileStatus`** · `packages/memory-store/ts/repo_map/notes/types.ts:7-14` · type · ×5 files · ×6 uses

```ts
export type FileStatus
```

<a id="interface-InterfaceKind"></a>

**`InterfaceKind`** · `packages/memory-store/ts/repo_map/notes/types.ts:103` · type · ×5 files · ×5 uses

```ts
export type InterfaceKind
```

<a id="interface-NotesReadOptions"></a>

**`NotesReadOptions`** · `packages/memory-store/ts/repo_map/notes/types.ts:77` · type · ×4 files · ×13 uses

```ts
export type NotesReadOptions
```

`commit`: read its tree instead of the working tree.

<a id="interface-NoteText"></a>

**`NoteText`** · `packages/memory-store/ts/repo_map/notes/types.ts:39-51` · interface · ×2 files · ×1 uses

```ts
export interface NoteText
```

The text of a note as its writer supplies it; each element of a list is one line.

<a id="interface-NoteWrite"></a>

**`NoteWrite`** · `packages/memory-store/ts/repo_map/notes/types.ts:79-85` · interface · ×2 files · ×1 uses

```ts
export interface NoteWrite extends NoteText, Partial<StoreOptions>
```

<a id="interface-NoteWriteResult"></a>

**`NoteWriteResult`** · `packages/memory-store/ts/repo_map/notes/types.ts:95` · type · ×2 files · ×2 uses

```ts
export type NoteWriteResult
```

`error`: why the note was refused.

<a id="interface-NotesConfirm"></a>

**`NotesConfirm`** · `packages/memory-store/ts/repo_map/notes/types.ts:97-101` · interface · ×2 files · ×1 uses

```ts
export interface NotesConfirm extends Partial<StoreOptions>
```

<a id="interface-NotesWrite"></a>

**`NotesWrite`** · `packages/memory-store/ts/repo_map/notes/types.ts:87-92` · interface · ×2 files · ×1 uses

```ts
export interface NotesWrite extends Partial<StoreOptions>
```

<a id="interface-SnapshotDiagnostics"></a>

**`SnapshotDiagnostics`** · `packages/memory-store/ts/repo_map/notes/types.ts:147-150` · interface · ×2 files · ×2 uses

```ts
export interface SnapshotDiagnostics
```

<a id="interface-NoteVersion"></a>

**`NoteVersion`** · `packages/memory-store/ts/repo_map/notes/types.ts:17` · type · ×1 files · ×0 uses

```ts
export type NoteVersion
```

Opaque; compare for equality only.
